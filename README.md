
# LinearComboConditioning.jl

This repository contains code and scripts used to generate the figures and
results of [Fast and accurate conditioning for large-scale and online Gaussian
process prediction problems](https://arxiv.org/abs/2605.02574).

So that tinkering with the specific results of the work is convenient, the code
is organized as a package. But please note that **at this time, this software is
not ready to be treated as a general-use package for this problem**. That is
certainly the longer-term goal, but there are several important features and
design decisions that I need to sort out before submitting it to the general
repos and being comfortable recommending it for general use.

As it stands, I am confident in the correctness of the code for the demos given
in `./paperscripts`. But for prediction regions that aren't perfect circles or
squares, for example, I have not defined general routines for extracting the
low-dimensional `Q` matrix. Similarly, there are some API design questions that
I have not committed to around how diagonal perturbations/measurement noise
should be communicated. For kernels like the Gaussian, the code needs to be able
to work with the un-perturbed kernel to do the global compression of the data
covariance matrix. But for kernels that are rough at the origin, that isn't
necessary. 

If you are interested in using this code for a specific application in the
immediate future, please open an issue or email me (Chris Geoga) and we can
discuss whether or not adding the specific features you need would be simple. In
plenty of cases it may be, and in that case I will happily work with you to get
that feature implemented. If you are interested to know when the more general
purpose version of this package is ready, please follow/star/whatever this repo.

