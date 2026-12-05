# Plain-English Explanation

## 1. What the project does

A neural network called ResNet-18 learns to recognise ten kinds of small images (aeroplanes, cats, ships and so on) from the CIFAR-10 dataset. Aditya trained it on a computer's CPU. I trained exactly the same network, on exactly the same images, on a graphics card (GPU), first in normal 32-bit numbers (FP32) and then in mixed precision (AMP), which uses 16-bit numbers where it is safe.

## 2. Why a GPU is faster

Training is mostly multiplying and adding millions of numbers, and most of those calculations do not depend on each other. A CPU has a few powerful cores; a GPU has thousands of simpler ones that do these calculations at the same time. That is why one pass over the training images took 706 seconds on the CPU and 33 seconds on the GPU.

## 3. What mixed precision is

A 16-bit number takes half the memory of a 32-bit number and the T4's Tensor Cores multiply 16-bit numbers much faster. AMP does the heavy multiplications in 16-bit but keeps the network's weights and the loss in 32-bit, so it keeps the accuracy. A "GradScaler" multiplies the loss by a large number before working out the gradients, so very small gradients do not round down to zero in 16-bit, and divides them back before the weights are updated.

## 4. How the comparison was kept fair

Everything that affects accuracy was copied from Aditya's run: the same 45,000 training and 5,000 validation images (chosen with the same random seed), the same order of images, the same learning settings and the same 10 epochs. The model was saved only when the validation loss improved, and the test images were used once, at the end. The only things that changed were the hardware and, for AMP, the number format.

## 5. How the time was measured

A GPU works in the background: the program can move on before the GPU has finished. So before starting and before stopping each timer, the program waits for the GPU to finish (`cuda.synchronize`). The GPU also does some one-off setup the first time it runs, so 20 practice steps were run first and not timed, and the network was then reset to exactly how it was before them.

## 6. What the results mean

The GPU trained 21 times faster than the CPU, and AMP made it a further 1.88 times faster, 40 times faster than the CPU overall. All three versions scored about 78.5 to 79.5% on the test images, which is the same within normal run-to-run variation. AMP also used 41% less GPU memory.

## 7. Why AMP is not twice as fast

Only some parts of a training step get faster with 16-bit numbers. Loading and preparing images on the CPU, copying them to the GPU, and some small operations do not. Once the big multiplications are faster, these other parts take up more of the time. Speeding up one part of a job moves the bottleneck somewhere else.
