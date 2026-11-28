# Frozen configuration for LOSO-Seen / LOSO-Unseen (docs/port/PREREG.md)

One configuration per dataset, DE's inner-validation choice in that dataset's
LOSO run (`select_arm.py <de_loso> --cell S3`), used for both representations.
Each line is committed before any S3p/S4 job of that dataset starts.

emoeegmc hp_pos: 15   # d64 lr3e-4 wd1e-4; select_arm, 56 subjects x 3 seeds, 2026-11-11, release port-4e4e4b7
faced hp_pos: 17   # d64 lr3e-4 wd0.1; select_arm, 123 subjects x 3 seeds, 2026-11-12, release port-4e4e4b7
emoeegmc linear hp_pos: 30   # wide grid, d64 lr1e-3 wd1e-4; select_arm lin_de, 56 subjects, seed 0, 2026-11-14, release port-812e5f5 (A3)
faced linear hp_pos: 31   # wide grid, d64 lr1e-3 wd1e-2; select_arm lin_de, 123 subjects, seed 0, 2026-11-14, release port-812e5f5 (A3)
