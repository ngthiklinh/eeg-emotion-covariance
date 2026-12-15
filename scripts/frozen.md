# Fixed configuration for LOSO-Seen / LOSO-Unseen

One configuration per dataset: the one DE's inner validation chose in that
dataset's LOSO run (`read.py select <de_loso> --cell S3`). Both representations
use it.

emoeegmc hp_pos: 15   # d64 lr3e-4 wd1e-4
faced hp_pos: 17   # d64 lr3e-4 wd0.1
emoeegmc linear hp_pos: 30   # wide grid, d64 lr1e-3 wd1e-4
faced linear hp_pos: 31   # wide grid, d64 lr1e-3 wd1e-2
