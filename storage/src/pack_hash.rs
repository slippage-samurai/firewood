// See the file LICENSE.md for licensing terms.

//! Independent Ethereum hashes from one level of a packed subtree.

use sha3::Digest;
use sha3::Keccak256;

/// Hash one preimage per output in input order. The trie builder handles
/// Ethereum's rule for inline child references.
pub(crate) fn batch(inputs: &[&[u8]], outputs: &mut [[u8; 32]]) {
    assert_eq!(inputs.len(), outputs.len());
    #[cfg(target_arch = "x86_64")]
    if inputs.len() >= 3 {
        if is_x86_feature_detected!("avx512f") {
            #[expect(unsafe_code)]
            // SAFETY: The runtime check covers every instruction in the x8 kernel.
            unsafe {
                x86::x8::hash(inputs, outputs);
            }
            return;
        }
        if is_x86_feature_detected!("avx2") {
            #[expect(unsafe_code)]
            // SAFETY: The x4 kernel requires only AVX2, detected above.
            unsafe {
                x86::x4::hash(inputs, outputs);
            }
            return;
        }
    }
    scalar(inputs, outputs);
}

fn scalar(inputs: &[&[u8]], outputs: &mut [[u8; 32]]) {
    for (src, dst) in inputs.iter().zip(outputs) {
        *dst = Keccak256::digest(src).into();
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    const RATE: usize = 136;
    const ROUNDS: [u64; 24] = [
        0x0000_0000_0000_0001,
        0x0000_0000_0000_8082,
        0x8000_0000_0000_808a,
        0x8000_0000_8000_8000,
        0x0000_0000_0000_808b,
        0x0000_0000_8000_0001,
        0x8000_0000_8000_8081,
        0x8000_0000_0000_8009,
        0x0000_0000_0000_008a,
        0x0000_0000_0000_0088,
        0x0000_0000_8000_8009,
        0x0000_0000_8000_000a,
        0x0000_0000_8000_808b,
        0x8000_0000_0000_008b,
        0x8000_0000_0000_8089,
        0x8000_0000_0000_8003,
        0x8000_0000_0000_8002,
        0x8000_0000_0000_0080,
        0x0000_0000_0000_800a,
        0x8000_0000_8000_000a,
        0x8000_0000_8000_8081,
        0x8000_0000_0000_8080,
        0x0000_0000_8000_0001,
        0x8000_0000_8000_8008,
    ];

    #[inline]
    const fn with_suffix<const N: usize>(input: &[u8]) -> [u8; N] {
        let mut block = [0; N];
        let (data, padding) = block
            .split_at_mut_checked(input.len())
            .expect("the final fragment fits in a rate block");
        #[expect(clippy::disallowed_methods, reason = "split at the exact input length")]
        data.copy_from_slice(input);
        // Ethereum uses Keccak's 0x01 suffix, including 0x81 for a single pad byte.
        *padding
            .first_mut()
            .expect("a full block always gets another block") = 1;
        block
    }

    // One Keccak-f[1600] state word per register. The five rows are the inverse
    // pi map with the corresponding rho offsets, so every rotate has an immediate.
    macro_rules! kernel {
        ($feature:literal, $width:literal, $vector:ty, $xor:path, $splat:path) => {
            use super::RATE;

            #[target_feature(enable = $feature)]
            fn permute(state: &mut [$vector; 25]) {
                let mut a = *state;
                for rc in super::ROUNDS {
                    macro_rules! parity {
                        ($i:literal) => {
                            xor3(xor3(a[$i], a[$i + 5], a[$i + 10]), a[$i + 15], a[$i + 20])
                        };
                    }
                    let c = [parity!(0), parity!(1), parity!(2), parity!(3), parity!(4)];
                    let d = [
                        $xor(c[4], rot!(c[1], 1)),
                        $xor(c[0], rot!(c[2], 1)),
                        $xor(c[1], rot!(c[3], 1)),
                        $xor(c[2], rot!(c[4], 1)),
                        $xor(c[3], rot!(c[0], 1)),
                    ];
                    macro_rules! lane {
                        ($i:literal, $n:literal) => {
                            rot!($xor(a[$i], d[$i % 5]), $n)
                        };
                    }
                    macro_rules! row {
                        ($b:expr, $c:expr, $d:expr, $e:expr, $f:expr) => {{
                            let (b, c, d, e, f) = ($b, $c, $d, $e, $f);
                            [chi(b,c,d), chi(c,d,e), chi(d,e,f), chi(e,f,b), chi(f,b,c)]
                        }};
                    }
                    let rows = [
                        row!($xor(a[0], d[0]), lane!(6,44), lane!(12,43), lane!(18,21), lane!(24,14)),
                        row!(lane!(3,28), lane!(9,20), lane!(10,3), lane!(16,45), lane!(22,61)),
                        row!(lane!(1,1), lane!(7,6), lane!(13,25), lane!(19,8), lane!(20,18)),
                        row!(lane!(4,27), lane!(5,36), lane!(11,10), lane!(17,15), lane!(23,56)),
                        row!(lane!(2,62), lane!(8,55), lane!(14,39), lane!(15,41), lane!(21,2)),
                    ];
                    a = rows.as_flattened().try_into().expect("five rows of five words");
                    a[0] = $xor(a[0], $splat(rc.cast_signed()));
                }
                *state = a;
            }

            #[inline]
            #[target_feature(enable = $feature)]
            fn absorb(state: &mut [$vector; 25], blocks: [&[u8; RATE]; $width]) {
                let words = blocks.map(|b| b.as_chunks::<8>().0);
                for (i, lane) in state.iter_mut().take(17).enumerate() {
                    let values = words.map(|row| {
                        i64::from_le_bytes(*row.get(i).expect("17 rate words"))
                    });
                    *lane = $xor(*lane, pack(values));
                }
                permute(state);
            }

            // Similarly sized leaves can be read straight from the caller's
            // buffers. Only the last partial word needs to be copied and padded.
            #[target_feature(enable = $feature)]
            fn finish(state: &mut [$vector; 25], msgs: [&[u8]; $width]) {
                state[16] = $xor(state[16], $splat(i64::MIN));
                let words = msgs[0].len() / 8;
                if msgs.iter().all(|m| m.len() / 8 == words) {
                    let parts = msgs.map(|m| m.as_chunks::<8>());
                    for (i, lane) in state.iter_mut().take(words).enumerate() {
                        let values = parts.map(|(row, _)| {
                            i64::from_le_bytes(*row.get(i).expect("same word count in each lane"))
                        });
                        *lane = $xor(*lane, pack(values));
                    }
                    let tail = parts.map(|(_, rem)| i64::from_le_bytes(super::with_suffix(rem)));
                    let lane = state.get_mut(words).expect("the suffix fits the rate block");
                    *lane = $xor(*lane, pack(tail));
                    permute(state);
                } else {
                    let padded = msgs.map(super::with_suffix);
                    absorb(state, padded.each_ref());
                }
            }

            #[target_feature(enable = $feature)]
            pub(in super::super) fn hash(inputs: &[&[u8]], mut outputs: &mut [[u8; 32]]) {
                // Different lengths can share lanes whenever they need the same
                // number of permutations. Leaves generally form one long run.
                for run in inputs.chunk_by(|a, b| a.len() / RATE == b.len() / RATE) {
                    let (dst, rest) = outputs.split_at_mut_checked(run.len())
                        .expect("one output per input");
                    outputs = rest;
                    #[expect(clippy::disallowed_methods, reason = "register width is 4 or 8")]
                    for (group, out) in run.chunks($width).zip(dst.chunks_mut($width)) {
                        if group.len() < 3 {
                            super::super::scalar(group, out);
                            continue;
                        }
                        let mut state = [$splat(0); 25];
                        let mut messages = [*group.first().expect("nonempty chunk"); $width];
                        for (message, src) in messages.iter_mut().zip(group) {
                            *message = src;
                        }
                        while messages[0].len() >= RATE {
                            let full = messages.each_mut().map(|m| {
                                let (block, tail) = m.split_first_chunk::<RATE>()
                                    .expect("all lanes have the same number of full blocks");
                                *m = tail;
                                block
                            });
                            absorb(&mut state, full);
                        }
                        finish(&mut state, messages);
                        let columns = [
                            unpack(state[0]), unpack(state[1]), unpack(state[2]), unpack(state[3]),
                        ];
                        for (i, dst) in out.iter_mut().enumerate() {
                            *dst = bytemuck::cast(columns.map(|c| {
                                *c.get(i).expect("output fits a lane")
                            }));
                        }
                    }
                }
            }
        };
    }

    pub(super) mod x8 {
        use std::arch::x86_64 as arch;
        use std::arch::x86_64::__m512i as V;

        macro_rules! rot {
            ($v:expr, $n:literal) => {
                arch::_mm512_rol_epi64::<$n>($v)
            };
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn xor3(a: V, b: V, c: V) -> V {
            arch::_mm512_ternarylogic_epi64::<0x96>(a, b, c)
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn chi(a: V, b: V, c: V) -> V {
            // Truth table of a ^ (!b & c).
            arch::_mm512_ternarylogic_epi64::<0xd2>(a, b, c)
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn pack([v0, v1, v2, v3, v4, v5, v6, v7]: [i64; 8]) -> V {
            arch::_mm512_set_epi64(v7, v6, v5, v4, v3, v2, v1, v0)
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn unpack(x: V) -> [i64; 8] {
            bytemuck::cast([
                arch::_mm512_castsi512_si256(x),
                arch::_mm512_extracti64x4_epi64::<1>(x),
            ])
        }

        kernel!(
            "avx512f",
            8,
            V,
            arch::_mm512_xor_si512,
            arch::_mm512_set1_epi64
        );
    }

    pub(super) mod x4 {
        use std::arch::x86_64 as arch;
        use std::arch::x86_64::__m256i as V;

        macro_rules! rot {
            ($v:expr, $n:literal) => {{
                let v = $v;
                arch::_mm256_or_si256(
                    arch::_mm256_slli_epi64::<$n>(v),
                    arch::_mm256_srli_epi64::<{ 64 - $n }>(v),
                )
            }};
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn xor3(a: V, b: V, c: V) -> V {
            arch::_mm256_xor_si256(a, arch::_mm256_xor_si256(b, c))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn chi(a: V, b: V, c: V) -> V {
            arch::_mm256_xor_si256(a, arch::_mm256_andnot_si256(b, c))
        }

        fn pack(words: [i64; 4]) -> V {
            bytemuck::cast(words)
        }
        fn unpack(x: V) -> [i64; 4] {
            bytemuck::cast(x)
        }

        kernel!(
            "avx2",
            4,
            V,
            arch::_mm256_xor_si256,
            arch::_mm256_set1_epi64x
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ethereum_empty_digest() {
        let mut out = [[0; 32]; 8];
        batch(&[&[][..]; 8], &mut out);
        let empty: [u8; 32] = Keccak256::digest([]).into();
        assert_eq!(out, [empty; 8]);
        assert_eq!(&empty[..4], &[0xc5, 0xd2, 0x46, 0x01]);
    }

    #[test]
    fn rate_boundaries_and_partial_groups() {
        let bytes: Vec<_> = (0..4096u32).map(|i| (i ^ (i >> 4)) as u8).collect();
        for size in [
            0, 1, 31, 32, 63, 64, 134, 135, 136, 137, 271, 272, 532, 2047,
        ] {
            let inputs: Vec<_> = (0..21).map(|i| &bytes[i..i + size]).collect();
            for n in 0..=inputs.len() {
                check(&inputs[..n]);
            }
        }
        let mixed: Vec<_> = (0..2048).map(|i| &bytes[i..i * 2]).collect();
        check(&mixed);
        // One permutation count, unequal word counts, then a partial final group.
        let lengths = [135, 8, 0, 33, 118, 90, 41, 37, 77, 136, 178, 271, 532, 544];
        check(&lengths.map(|n| &bytes[..n]));
    }

    fn check(inputs: &[&[u8]]) {
        let mut expected = vec![[0; 32]; inputs.len()];
        scalar(inputs, &mut expected);
        let mut out = vec![[0; 32]; inputs.len()];
        batch(inputs, &mut out);
        assert_eq!(out, expected);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            out.fill([0; 32]);
            #[expect(unsafe_code)]
            // SAFETY: Exercise the narrower kernel even on an AVX-512 test host.
            unsafe {
                x86::x4::hash(inputs, &mut out);
            }
            assert_eq!(out, expected);
        }
    }
}
