#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 09:53:49 2026

@author: ido
"""

import torch
import torch.nn.functional as F
from torch import nn

in_channel = 1

inter_mode = 'bicubic'
align_corners_mode = False
if inter_mode == 'nearest':
    align_corners_mode = None
else:
    align_corners_mode = False

class EncoderDecoderWithSkipConnectionsLight(nn.Module):
    def __init__(self):
        super(EncoderDecoderWithSkipConnectionsLight, self).__init__()

        # Encoder layers
        self.enc1 = nn.Conv2d(in_channel, 16, kernel_size=3, padding=1) # Input channels, here 1
        self.enc2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.enc3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.enc4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        # Decoder layers
        # The input channels in the decoder must account for the concatenated skip connection
        self.dec1 = nn.Conv2d(128 + 64, 64, kernel_size=3, padding=1)
        self.dec2 = nn.Conv2d(64 + 32, 32, kernel_size=3, padding=1)
        self.dec3 = nn.Conv2d(32 + 16, 16, kernel_size=3, padding=1)
        self.out_conv = nn.Conv2d(16, in_channel, kernel_size=3, padding=1) # Output channels matching input

    def forward(self, x):
        # Encoder
        enc1_out = F.relu(self.enc1(x)) # 256x256, 16c
        pool1 = F.max_pool2d(enc1_out, kernel_size=2, stride=2) # 128x128

        enc2_out = F.relu(self.enc2(pool1)) # 128x128, 32c
        pool2 = F.max_pool2d(enc2_out, kernel_size=2, stride=2) # 64x64

        enc3_out = F.relu(self.enc3(pool2)) # 64x64, 64c
        pool3 = F.max_pool2d(enc3_out, kernel_size=2, stride=2) # 32x32

        enc4_out = F.relu(self.enc4(pool3)) # 32x32, 128c

        # Decoder with upsampling and skip connections (concatenation)
        # Upsample and concatenate with corresponding encoder output
        dec1_in = F.interpolate(enc4_out, scale_factor=2, mode=inter_mode) # 64x64, 128c
        dec1_in = torch.cat([dec1_in, enc3_out], dim=1) # Concat along channel dimension
        dec1_out = F.relu(self.dec1(dec1_in))

        dec2_in = F.interpolate(dec1_out, scale_factor=2, mode=inter_mode) # 128x128, 64c
        dec2_in = torch.cat([dec2_in, enc2_out], dim=1) # 128x128
        dec2_out = F.relu(self.dec2(dec2_in))

        dec3_in = F.interpolate(dec2_out, scale_factor=2, mode=inter_mode) # 256x256
        dec3_in = torch.cat([dec3_in, enc1_out], dim=1) # 256x256
        dec3_out = F.relu(self.dec3(dec3_in))
        # Output layer
        # Output can use sigmoid for pixel values between 0 and 1
        return torch.sigmoid(self.out_conv(dec3_out))

class EncoderDecoderWithSkipConnectionsHeavy(nn.Module):
    def __init__(self):
        super(EncoderDecoderWithSkipConnectionsHeavy, self).__init__()

        # Encoder layers
        self.enc1 = nn.Conv2d(in_channel, 32, kernel_size=3, padding=1) # Input channels, here 1
        self.enc2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.enc3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.enc4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)

        # Decoder layers
        # The input channels in the decoder must account for the concatenated skip connection
        self.dec1 = nn.Conv2d(256 + 128, 128, kernel_size=3, padding=1)
        self.dec2 = nn.Conv2d(128 + 64, 64, kernel_size=3, padding=1)
        self.dec3 = nn.Conv2d(64 + 32, 32, kernel_size=3, padding=1)
        self.out_conv = nn.Conv2d(32, in_channel, kernel_size=3, padding=1) # Output channels matching input

    def forward(self, x):
        # Encoder
        enc1_out = F.relu(self.enc1(x)) # 256x256, 16c
        pool1 = F.max_pool2d(enc1_out, kernel_size=2, stride=2) # 128x128

        enc2_out = F.relu(self.enc2(pool1)) # 128x128, 32c
        pool2 = F.max_pool2d(enc2_out, kernel_size=2, stride=2) # 64x64

        enc3_out = F.relu(self.enc3(pool2)) # 64x64, 64c
        pool3 = F.max_pool2d(enc3_out, kernel_size=2, stride=2) # 32x32

        enc4_out = F.relu(self.enc4(pool3)) # 32x32, 128c

        # Decoder with upsampling and skip connections (concatenation)
        # Upsample and concatenate with corresponding encoder output
        dec1_in = F.interpolate(enc4_out, scale_factor=2, mode=inter_mode) # 64x64, 128c
        dec1_in = torch.cat([dec1_in, enc3_out], dim=1) # Concat along channel dimension
        dec1_out = F.relu(self.dec1(dec1_in))

        dec2_in = F.interpolate(dec1_out, scale_factor=2, mode=inter_mode) # 128x128, 64c
        dec2_in = torch.cat([dec2_in, enc2_out], dim=1) # 128x128
        dec2_out = F.relu(self.dec2(dec2_in))

        dec3_in = F.interpolate(dec2_out, scale_factor=2, mode=inter_mode) # 256x256
        dec3_in = torch.cat([dec3_in, enc1_out], dim=1) # 256x256
        dec3_out = F.relu(self.dec3(dec3_in))

        # Output layer
        # Output can use sigmoid for pixel values between 0 and 1
        return torch.sigmoid(self.out_conv(dec3_out))
