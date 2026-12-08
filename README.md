# CNN_DirectionLearning

Training a Convolutional Neural Network to learn to detect North from images from the AntEye dataset, randomly rotated along the yaw axis.
Python, py, Pytorch, WandB, sklearn, numpy, matplotlib, pickle.

This project uses images from the AntEye dataset already unwrapped into rectangular panoramas and manually yaw rotated so that North is in the centre.
The AntEye dataset can be downloaded from Figshare: https://doi.org/10.6084/m9.figshare.30383653

The dataloader handles rotating the image by a random value left or right and creates a one-hot encoded label with a Gaussian distribution centred on the True label (North).
The Gaussian distribution allows for a partial credit training paradigm where the model receives reward if the prediction lies within the label distribution, but the reward is greater the closer to the True Label the prediction is.

Bash command to run the simulations when in the outer project folder: python3 main.py --GPU 0
If your computer has a GPU, the GPU will be set to device, if not the CPU will be used.
If you have a second GPU, you can run two simulations concurrently by typing the command into another terminal and replacing '--GPU 0' with '--GPU 1'

The folder SimulationSettings holds two settings files which correspond to the --GPU # used in the bash command (0 or 1).
In the settings files you can change the data path, save path, model to use, number of training epochs, and other simulation parameters.
This should be the only file you need to edit.

The main.py file and 'src.Setup.py' handle the running of the simulations from the bash command.

the 'src' folder contains all other files and functions including model architectures, data loader, training, validation and test loops, and plotting functions.
The file 'DL_GO.py' contains the main script.

the 'plottingP3Direction.py' script contains plotting functions to create a confusion matrix of test labels and predictions, and polar plots where the True Label and Prediction pairs are plotted.

# Example of a multi-faceted results plot that includes polar prediction plots, cartesian prediction plot and a confusion matrix.
<img width="229" height="355" alt="DirectionLearning_AllPlots" src="https://github.com/user-attachments/assets/78ac2a23-98fa-41b7-9527-417a073ead40" />


# Peak distance box plot. Results from various model sizes over a range of resolutions.
<img width="446" height="302" alt="DirectionLearning_PeakDist_Box" src="https://github.com/user-attachments/assets/89676bcc-7e01-48e1-8a7d-f4b94eada9be" />




