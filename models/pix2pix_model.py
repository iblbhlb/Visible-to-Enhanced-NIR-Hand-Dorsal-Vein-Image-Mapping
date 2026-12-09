import torch
from .base_model import BaseModel
from . import networks

import torch.nn.functional as F
from PIL import Image
import cv2 as cv
import numpy as np
from torch import nn
from torchvision import transforms

PATH = "/Users/mrchen/reserch/pytorch-CycleGAN-and-pix2pix/new_struction/dataset/utils/outfile.npy"

def pil_to_cv(image_pil):
    return cv.cvtColor(np.asarray(image_pil), cv.COLOR_RGB2BGR)

def cv_to_pil(image_cv):
    return Image.fromarray(cv.cvtColor(image_cv, cv.COLOR_BGR2RGB))

def tensor_to_cv(tensor):
    tensor = tensor.detach().squeeze(0)
    array = tensor.cpu().numpy()
    maxValue = array.max()
    array = array * 255 / maxValue
    mat = np.uint8(array)
    mat = mat.transpose(1, 2, 0)
    return cv.cvtColor(mat, cv.COLOR_RGB2BGR)

def conv_operator(x, kernel):
    in_channels = x.shape[1]
    gy = F.conv2d(x, kernel.repeat(1, in_channels, 1, 1), stride=1, padding=1,)
    return gy

def gabor(src_bgr_img, gabor_file_path=PATH):
    pi = np.pi
    s = 1
    M = 3
    N = 8
    bandwidth = 0.6
    Sigma = np.zeros(M)
    gamma = np.sin(pi / 2 / N) * (2 ** bandwidth + 1) / (2 ** bandwidth - 1)
    v = gamma * pow(2 * np.log(2), 1 / 2) / np.sin(pi / (2 * N))
    theta = np.arange(0, pi, pi / N)
    Omega = np.zeros(M)

    Sigma[0] = 12 * s
    for i in range(1, M):
        Sigma[i] = Sigma[i - 1] * (v + pow(2 * np.log(2), 1 / 2)) / (v - pow(2 * np.log(2), 1 / 2))


    for i in range(0, M):
        Omega[i] = v / Sigma[i]

    ksize = 6 * round(Sigma[-1]) + 1
    ksize = int(ksize)

    S = 1 / Sigma
    F = Omega / (2 * pi)
    W = theta
    P = 0
    Gabors = np.zeros([M, N, ksize, ksize])

    Gabors = np.load(gabor_file_path)

    # I = cv.imread(in_path)
    I = src_bgr_img
    hight, width, depth = I.shape
    I = I[:, :, -1]
    Image_result = np.zeros([M, N, hight, width])

    for m in range(0, M):
        for theta_n in range(0, N):
            I = I.astype(np.float64)
            GABOUT = cv.filter2D(I, -1, kernel=Gabors[m, theta_n], borderType=cv.BORDER_REPLICATE)
            Image_result[m, theta_n] = GABOUT

    tmp1 = np.zeros([hight, width]).reshape([1, hight, width])
    Image_result = Image_result.reshape([M * N, hight, width])
    Image_result = np.concatenate((Image_result, tmp1))
    fuse_image = np.min(Image_result, axis=0)

    fuse_image = 1 - (fuse_image - np.min(fuse_image)) / (np.max(fuse_image) - np.min(fuse_image))

    fuse_image = fuse_image.astype(np.float32)
    fuse_image = cv.cvtColor(fuse_image, cv.COLOR_GRAY2BGR)
    return fuse_image

def transform(input):
    transform_list = []
    transform_list.append(transforms.Lambda(lambda input:tensor_to_cv(input)))
    transform_list.append(transforms.Lambda(lambda input:gabor(input, "outfile.npy")))
    transform_list.append(transforms.ToTensor())
    transform = transforms.Compose(transform_list)
    return transform(input)


class gabor_loss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        gt1 = transform(x)
        gt2 = transform(y)
        return torch.mean(torch.pow((gt1 - gt2), 2))


class Pix2PixModel(BaseModel):
    """ This class implements the pix2pix model, for learning a mapping from input images to output images given paired data.

    The model training requires '--dataset_mode aligned' dataset.
    By default, it uses a '--netG unet256' U-Net generator,
    a '--netD basic' discriminator (PatchGAN),
    and a '--gan_mode' vanilla GAN loss (the cross-entropy objective used in the orignal GAN paper).

    pix2pix paper: https://arxiv.org/pdf/1611.07004.pdf
    """
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        """Add new dataset-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.

        For pix2pix, we do not use image buffer
        The training objective is: GAN Loss + lambda_L1 * ||G(A)-B||_1
        By default, we use vanilla GAN loss, UNet with batchnorm, and aligned datasets.
        """
        # changing the default  values to match the pix2pix paper (https://phillipi.github.io/pix2pix/)
        # parser.set_defaults(norm='batch', netG='unet_256', dataset_mode='aligned')
        parser.set_defaults(norm='batch', dataset_mode='aligned')
        # parser.set_defaults(norm='batch', dataset_mode='single')
        if is_train:
            parser.set_defaults(pool_size=0, gan_mode='vanilla')
            parser.add_argument('--lambda_L1', type=float, default=100.0, help='weight for L1 loss')
            parser.add_argument('--lambda_gabor', type=float, default=1.0, help='weight for the Gabor-response consistency loss; set 0 to train a vanilla Pix2Pix baseline without the Gabor term')

        return parser

    def __init__(self, opt):
        """Initialize the pix2pix class.

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseModel.__init__(self, opt)
        # specify the training losses you want to print out. The training/test scripts will call <BaseModel.get_current_losses>
        self.loss_names = ['G_GAN', 'G_L1', 'D_real', 'D_fake', 'G_Gabor']
        # specify the images you want to save/display. The training/test scripts will call <BaseModel.get_current_visuals>
        self.visual_names = ['real_A', 'fake_B', 'real_B']
        # specify the models you want to save to the disk. The training/test scripts will call <BaseModel.save_networks> and <BaseModel.load_networks>
        if self.isTrain:
            self.model_names = ['G', 'D']
        else:  # during test time, only load G
            self.model_names = ['G']
        # define networks (both generator and discriminator)
        self.netG = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm,
                                      not opt.no_dropout, opt.init_type, opt.init_gain, self.gpu_ids)

        if self.isTrain:  # define a discriminator; conditional GANs need to take both input and output images; Therefore, #channels for D is input_nc + output_nc
            self.netD = networks.define_D(opt.input_nc + opt.output_nc, opt.ndf, opt.netD,
                                          opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)

        if self.isTrain:
            # define loss functions
            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            # self.criterionL1 = torch.nn.MSELoss()
            self.criterionL1 = torch.nn.L1Loss()
            self.criterionGabor = gabor_loss().to(self.device)
            # initialize optimizers; schedulers will be automatically created by function <BaseModel.setup>.
            self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D = torch.optim.Adam(self.netD.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)

    def set_input(self, input):
        """Unpack input data from the dataloader and perform necessary pre-processing steps.

        Parameters:
            input (dict): include the data itself and its metadata information.

        The option 'direction' can be used to swap images in domain A and domain B.
        """
        AtoB = self.opt.direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        self.image_paths = input['A_paths' if AtoB else 'B_paths']

    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        self.fake_B = self.netG(self.real_A)  # G(A)

    def backward_D(self):
        """Calculate GAN loss for the discriminator"""
        # Fake; stop backprop to the generator by detaching fake_B
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)  # we use conditional GANs; we need to feed both input and output to the discriminator
        pred_fake = self.netD(fake_AB.detach())
        self.loss_D_fake = self.criterionGAN(pred_fake, False)
        # Real
        real_AB = torch.cat((self.real_A, self.real_B), 1)
        pred_real = self.netD(real_AB)
        self.loss_D_real = self.criterionGAN(pred_real, True)
        # combine loss and calculate gradients
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5
        self.loss_D.backward()

    def backward_G(self):
        """Calculate GAN and L1 loss for the generator"""
        # First, G(A) should fake the discriminator
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)
        pred_fake = self.netD(fake_AB)
        self.loss_G_GAN = self.criterionGAN(pred_fake, True)
        # Second, G(A) = B
        self.loss_G_L1 = self.criterionL1(self.fake_B, self.real_B) * self.opt.lambda_L1
        # add gabor loss (skipped entirely when lambda_gabor == 0, i.e., vanilla Pix2Pix baseline)
        if getattr(self.opt, 'lambda_gabor', 1.0) > 0:
            self.loss_G_Gabor = self.criterionGabor(self.fake_B, self.real_B) * self.opt.lambda_gabor
        else:
            self.loss_G_Gabor = torch.tensor(0.0, device=self.fake_B.device)
        # combine loss and calculate gradients
        self.loss_G = self.loss_G_GAN + self.loss_G_L1 + self.loss_G_Gabor
        self.loss_G.backward()

    def optimize_parameters(self):
        self.forward()                   # compute fake images: G(A)
        # update D
        self.set_requires_grad(self.netD, True)  # enable backprop for D
        self.optimizer_D.zero_grad()     # set D's gradients to zero
        self.backward_D()                # calculate gradients for D
        self.optimizer_D.step()          # update D's weights
        # update G
        self.set_requires_grad(self.netD, False)  # D requires no gradients when optimizing G
        self.optimizer_G.zero_grad()        # set G's gradients to zero
        self.backward_G()                   # calculate graidents for G
        self.optimizer_G.step()             # udpate G's weights
