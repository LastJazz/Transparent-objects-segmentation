import numpy as np
import torch
import torch.nn as nn
import math
import torch.utils.model_zoo as model_zoo
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from mmseg.models.backbones.vit import VisionTransformer
from mmseg.models.backbones.resnet import ResNet
from mmseg.models.backbones.p2t import PyramidPoolingTransformer, p2t_tiny, p2t_small, p2t_base, p2t_large
from mmseg.models.utils.shape_up_down import *
from mmseg.models.utils.fuse_module_v1 import TC_Fuse_v1, conv_inner_bn_relu
# from mmseg.models.utils.fuse_module_v2 import TC_Fuse_v2, conv_inner_bn_relu
from mmseg.models.utils.fuse_module_v3 import TC_Fuse_v3, Fuse_attention, conv_inner_bn_relu
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import FFN, MultiheadAttention
from mmengine.logging import print_log
from mmengine.model import BaseModule, ModuleList
from mmengine.model.weight_init import (constant_init, kaiming_init,
                                        trunc_normal_)
from mmengine.runner.checkpoint import CheckpointLoader, load_state_dict
from mmseg.registry import MODELS
from torch.nn.modules.module import T
from mmseg.models.utils.shape_convert import nlc_to_nchw
from mmseg.models.utils.High_Lowfrequency import HighDctFrequencyExtractor, LowDctFrequencyExtractor

@MODELS.register_module()
class Co_ResNetVit_V3(BaseModule):
    def __init__(self,
                 # ResNet:
                 resnet_depth=50,
                 resnet_out_indice=(0, 1, 2, 3),
                 resnet_norm_eval=False,
                 # vit:
                 # p2t配置
                 img_size=512,
                 patch_size=4,
                 embed_dims=[64, 128, 320, 512],
                 num_heads=[1, 2, 5, 8],
                 mlp_ratios=[8, 8, 4, 4],
                 qkv_bias=True,
                 depths=[3, 4, 18, 3],
                 p2t_pretrained=True,
                 # 初始化配置
                 # co-fuse=cfg:
                 fusion_stage=[1, 2, 3, 4],
                 out_indices=(0, 1, 2, 3),
                 init_cfg=None
                 ):
        super().__init__(init_cfg=init_cfg)
        self.resnet_depth = resnet_depth
        self.resnet_out_indice = resnet_out_indice
        self.fusion_stage = fusion_stage
        self.out_indices = out_indices

        # initalize ResNet backbone
        self.resnet = ResNet(depth=self.resnet_depth,
                             in_channels=3,
                             out_indices=self.resnet_out_indice,
                             norm_eval=resnet_norm_eval,
                             style='pytorch',
                             init_cfg=dict(type='Pretrained', checkpoint='open-mmlab://resnet50_v1c'))

        # 初始化MixVit主干
        p2t_init_cfg = None
        if p2t_pretrained:
            p2t_init_cfg = dict(type='Pretrained', checkpoint='mmsegmentation/checkpoint/p2t_base.pth')

        self.p2t = p2t_base(
            img_size=512,
            patch_size=4,
            embed_dims=[64, 128, 320, 512],
            num_heads=[1, 2, 5, 8],
            mlp_ratios=[8, 8, 4, 4],
            qkv_bias=True,
            depths=[3, 4, 18, 3],
            init_cfg=p2t_init_cfg)
        # self.p2t = p2t_small(
        #     img_size=512,
        #     patch_size=4,
        #     embed_dims=[64, 128, 320, 512],
        #     num_heads=[1, 2, 5, 8],
        #     mlp_ratios=[8, 8, 4, 4],
        #     qkv_bias=True,
        #     depths=[2, 2, 9, 3],
        #     init_cfg=p2t_init_cfg)
        # self.p2t = p2t_large(
        #     img_size=512,
        #     patch_size=4,
        #     embed_dims=[64, 128, 320, 512],
        #     num_heads=[1, 2, 6, 8],
        #     mlp_ratios=[8, 8, 4, 4],
        #     qkv_bias=True,
        #     depths=[3, 8, 27, 3],
        #     init_cfg=p2t_init_cfg)
        # self.p2t = p2t_tiny(
        #     img_size=512,
        #     patch_size=4,
        #     embed_dims=[48, 96, 240, 384],
        #     num_heads=[1, 2, 5, 8],
        #     mlp_ratios=[8, 8, 4, 4],
        #     qkv_bias=True,
        #     depths=[2, 2, 6, 3],
        #     init_cfg=p2t_init_cfg)

        ################### fusion cfg###############
        self.fusion_channels = [(64, 256, 64, 4, 4, 64),
                                (128, 512, 128, 4, 4, 128),
                                (320, 1024, 320, 8, 8, 320),
                                (512, 2048, 512, 16, 8, 512)]
        ################
        self.attention_channels = [(64, 256, 64, 4, 64),
                                (128, 512, 128, 4, 128),
                                (320, 1024, 320, 8, 320),
                                (512, 2048, 512, 16, 512)]
        # self.fusion_channels = [(64, 64, 64, 4, 4, 64),
        #                         (128, 128, 128, 4, 4, 128),
        #                         (320, 256, 320, 8, 8, 320),
        #                         (512, 512, 512, 16, 8, 512)]
        # self.fusion_channels = [(48, 64, 48, 4, 4, 48),
        #                         (96, 128, 96, 4, 4, 96),
        #                         (240, 256, 240, 8, 8, 240),
        #                         (384, 512, 384, 16, 8, 384)]

        fuse_block = []
        atten_block = []
        #############################################
        # for m in range(len(self.fusion_stage)):  # fuse_block=[fuse0,fuse1,fuse2,fuse3]
        #     c1, c2, c3, c4, c5, c6 = self.fusion_channels[m]
        #     fuse_block.append(TC_Fuse_v1(c1, c2, c3, c4, c5, c6))
        # self.fuse_block = nn.ModuleList(fuse_block)
        #############################################
        for m in range(len(self.fusion_stage)):  # fuse_block=[fuse0,fuse1,fuse2,fuse3]
            c1, c2, c3, c4, c5, c6 = self.fusion_channels[m]
            d1, d2, d3, d4, d5 = self.attention_channels[m]
            fuse_block.append(TC_Fuse_v3(c1, c2, c3, c4, c5, c6))
            atten_block.append(Fuse_attention(d1, d2, d3, d4, d5))
        self.fuse_block = nn.ModuleList(fuse_block)
        self.atten_block = nn.ModuleList(atten_block)
        ######################Encoder branch#######################
        self.cnn_block = nn.ModuleList([self.resnet, self.resnet.layer2, self.resnet.layer3, self.resnet.layer4])

        self.p2t_patched = self.p2t.patch_embeds
        self.p2t_layers = self.p2t.blocks
        self.p2t_convs = self.p2t.d_convs_list
        # self.mit_layers = self.MixVit.layers

        ######################Decoder branch#######################

        # self.all_cat = PyramidPoolAgg(stride=1)  # 对主干输出的四个阶段的特征图进行HW统一并拼接，并且将HW统一为H0//32,W0//32
        # self.proj_inner = conv_inner_bn_relu(64 + 128 + 320 + 512, 512)  # 对上述拼接后的特征进行降通道与特征提取

        #############2025.11.21##############
        self.stage1_fusion_conv = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
                                                nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(),
                                                nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU()
                                                )
        self.level1_fusion_conv = nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU())

        self.proj_inner_1 = conv_inner_bn_relu(256, 128)  # 对上述拼接后的特征进行降通道与特征提取

        self.stage2_fusion_conv = nn.Sequential(nn.Conv2d(256, 320, 3, 2, 1), nn.BatchNorm2d(320), nn.ReLU(),
                                                nn.Conv2d(320, 320, 3, 1, 1), nn.BatchNorm2d(320), nn.ReLU(),
                                                nn.Conv2d(320, 320, 3, 1, 1), nn.BatchNorm2d(320), nn.ReLU()
                                                )
        self.level2_fusion_conv = nn.Sequential(nn.Conv2d(640, 640, 3, 1, 1), nn.BatchNorm2d(640), nn.ReLU())

        self.proj_inner_2 = conv_inner_bn_relu(640, 320)  # 对上述拼接后的特征进行降通道与特征提取

        self.stage3_fusion_conv = nn.Sequential(nn.Conv2d(640, 640, 3, 2, 1), nn.BatchNorm2d(640), nn.ReLU(),
                                                nn.Conv2d(640, 640, 3, 1, 1), nn.BatchNorm2d(640), nn.ReLU(),
                                                nn.Conv2d(640, 640, 3, 1, 1), nn.BatchNorm2d(640), nn.ReLU()
                                                )
        self.level3_fusion_conv = nn.Sequential(nn.Conv2d(1152, 1152, 3, 1, 1), nn.BatchNorm2d(1152), nn.ReLU())

        self.all_cat = PyramidPoolAgg(stride=1)  # 对主干输出的四个阶段的特征图进行HW统一并拼接，并且将HW统一为H0//32,W0//32
        self.proj_inner_3 = conv_inner_bn_relu(1152, 512)  # 对上述拼接后的特征进行降通道与特征提取
        ########################tiny###################
        # self.stage1_fusion_conv = nn.Sequential(nn.Conv2d(48, 96, 3, 2, 1), nn.BatchNorm2d(96), nn.ReLU(),
        #                                         nn.Conv2d(96, 96, 3, 1, 1), nn.BatchNorm2d(96), nn.ReLU(),
        #                                         nn.Conv2d(96, 96, 3, 1, 1), nn.BatchNorm2d(96), nn.ReLU())
        # self.level1_fusion_conv = nn.Sequential(nn.Conv2d(192, 192, 3, 1, 1), nn.BatchNorm2d(192), nn.ReLU())
        #
        # self.proj_inner_1 = conv_inner_bn_relu(192, 96)  # 对上述拼接后的特征进行降通道与特征提取
        #
        # self.stage2_fusion_conv = nn.Sequential(nn.Conv2d(192, 240, 3, 2, 1), nn.BatchNorm2d(240), nn.ReLU(),
        #                                         nn.Conv2d(240, 240, 3, 1, 1), nn.BatchNorm2d(240), nn.ReLU(),
        #                                         nn.Conv2d(240, 240, 3, 1, 1), nn.BatchNorm2d(240), nn.ReLU())
        # self.level2_fusion_conv = nn.Sequential(nn.Conv2d(480, 480, 3, 1, 1), nn.BatchNorm2d(480), nn.ReLU())
        #
        # self.proj_inner_2 = conv_inner_bn_relu(480, 240)  # 对上述拼接后的特征进行降通道与特征提取
        #
        # self.stage3_fusion_conv = nn.Sequential(nn.Conv2d(480, 480, 3, 2, 1), nn.BatchNorm2d(480), nn.ReLU(),
        #                                         nn.Conv2d(480, 480, 3, 1, 1), nn.BatchNorm2d(480), nn.ReLU(),
        #                                         nn.Conv2d(480, 480, 3, 1, 1), nn.BatchNorm2d(480), nn.ReLU())
        # self.level3_fusion_conv = nn.Sequential(nn.Conv2d(864, 864, 3, 1, 1), nn.BatchNorm2d(864), nn.ReLU())
        #
        # self.all_cat = PyramidPoolAgg(stride=1)  # 对主干输出的四个阶段的特征图进行HW统一并拼接，并且将HW统一为H0//32,W0//32
        # self.proj_inner_3 = conv_inner_bn_relu(864, 384)  # 对上述拼接后的特征进行降通道与特征提取
        ######################补充高通和低通滤波器##########################
        self.highdct = HighDctFrequencyExtractor()
        self.lowdct = LowDctFrequencyExtractor()
        ################################################################
        self.vit = VisionTransformer(
            img_size=16,
            patch_size=1,
            in_channels=512,
            embed_dims=512,
            num_layers=1,
            num_heads=8,
            mlp_ratio=4,
            out_indices=-1,
            with_cls_token=True,
            output_cls_token=False,
            pretrained=None,
            init_cfg=dict(type='Pretrained',
                            checkpoint='/home/pola/PycharmProjects/LJF/mmsegmentation/PretrainWeights/vit_base_p16_224.pth'))

    def init_weights(self):
        """自定义权重初始化方法"""
        # 初始化ResNet（会加载预训练权重）
        if hasattr(self.resnet, 'init_weights'):
            self.resnet.init_weights()

        # 初始化ViT
        if hasattr(self.p2t, 'init_weights'):
            self.p2t.init_weights()

            # 初始化ViT
        if hasattr(self.vit, 'init_weights'):
            self.vit.init_weights()

        # 初始化新增层
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, input):
        """
        forward function
        :param inputs: (B,3,512,512)
        :return:All for 4 layers,
        three outs in each layer, including:
         cnn-branch output, (B,C,H,W)
         vit-btanch output, (B,768,32,32)
         main-stem output,(B,C,H,W)
        """
        out_main = []
        high_freq = self.highdct(input)
        low_freq = self.lowdct(input)
        # input_high = torch.cat([high_freq, input],dim=1)
        # input_low = torch.cat([low_freq, input], dim=1)
        input_high = high_freq
        # input_high = input
        input_low = low_freq
        input_vit = input_low  # original vit input,(B,3,512,512)
        # input_vit = input
        B = input_vit.shape[0]
        input_cnn = self.resnet.conv1(input_high)
        input_cnn = self.resnet.norm1(input_cnn)
        input_cnn = self.resnet.relu(input_cnn)
        input_cnn = self.resnet.maxpool(input_cnn)
        for i in range(len(self.fusion_stage)):
            layer_name = self.resnet.res_layers[i]
            res_layer = getattr(self.resnet, layer_name)
            x_cnn = res_layer(input_cnn)
            # if i == 0:
            #     input_cnn = input  # original cnn input,(B,3,512,512)
            #     x_cnn = self.cnn_block[i](input_cnn)[0]  # cnn输出第一层(B,256,128,128)
            # else:
            #     x_cnn = self.cnn_block[i](input_cnn)

            input_vit, (H, W) = self.p2t_patched[i](input_vit)
            for blk in self.p2t_layers[i]:
                input_vit = blk(input_vit, H, W, self.p2t_convs[i])
            x_vit = input_vit.reshape(B, H, W, -1).permute(0, 3, 1, 2)
            ####################mixvit########################
            # x, hw_shape = self.MixVit.layers[i][0](input_vit)
            # for block in self.MixVit.layers[i][1]:
            #     x = block(x, hw_shape)
            # x = self.MixVit.layers[i][2](x)
            # x_vit = nlc_to_nchw(x, hw_shape)
            ###################################################
            # for i, layer in enumerate(self.MixVit.layers):
            #     x, hw_shape = layer[0](input_vit)
            #     for block in layer[1]:
            #         x = block(x, hw_shape)
            #     x = layer[2](x)
            #     x_vit = nlc_to_nchw(x, hw_shape)

            # 特征融合：(B,ct,Hi,Wi),(B,cc,Hi,Wi)~(B,ci,Hi,Wi),(B,ct,Hi,Wi),(B,cc,Hi,Wi)
            ############################10.4消融##################################
            # xt_next, xc_next, x_main = self.fuse_block[i](x_vit, x_cnn)

            xt_next, xc_next= self.fuse_block[i](x_vit, x_cnn)
            x_main = self.atten_block[i](x_vit, x_cnn)

            input_cnn = xc_next
            input_vit = xt_next
            # input_cnn = x_cnn
            # input_vit = x_vit
            if i in self.out_indices:
                out_main.append(x_main)


        # 对主干中输出的四个阶段的特征图进行拼接降通道
        # x_main_all = self.all_cat(out_main)  # HW统一为第四阶段大小，即H0//32,W0//32
        # x_out = self.proj_inner(x_main_all)  # 对上述拼接后的特征进行降通道与特征提取，输出后的特征通道为(B,1024,16,16)
        ##################2025.11.21对阶段1修改################
        out_main_new = []
        out1 = out_main[0]#阶段1特征(B,64,H/4,W/4)
        out1_ori = out1#阶段1特征(B,64,H/4,W/4)
        out1 = self.stage1_fusion_conv(out1)#阶段1特征(B,128,H/8,W/8)
        out2 = self.level1_fusion_conv(torch.cat((out1, out_main[1]),1))#阶段1,2特征(B,256,H/8,W/8)
        out2_ori = self.proj_inner_1(out2)#阶段2特征(B,128,H/8,W/8)
        out2 = self.stage2_fusion_conv(out2)#阶段2特征(B,320,H/16,W/16)
        out3 = self.level2_fusion_conv(torch.cat((out2, out_main[2]), 1))  # 阶段2,3特征(B,640,H/16,W/16)
        out3_ori = self.proj_inner_2(out3)#阶段3特征(B,320,H/16,W/16)
        out3 = self.stage3_fusion_conv(out3)  # 阶段2特征(B,640,H/32,W/32)
        out4 = self.level3_fusion_conv(torch.cat((out3, out_main[3]), 1))  # 阶段3,4特征(B,1152,H/32,W/32)
        # out_main_new.append(out1,out2,out3, out4)#阶段1,2,3,4特征
        # x_main_all = self.all_cat(out_main_new)  # HW统一为第四阶段大小，即H0//32,W0//32
        x_out = self.proj_inner_3(out4)  # 对上述拼接后的特征进行降通道与特征提取，输出后的特征通道为(B,512,H/32=16,W/32=16)


        # 输入到vit中进行解码
        #
        x_out = self.vit(x_out)  # 将通道数1024的特征图先把HW展平，变为(B,HW,512)，然后利用线性变为(B,HW,768),但此处将embed-dim设为256，因此是(B,HW,256)

        ##############11.28############
        out_final=[]
        out_final.append(out1_ori)
        out_final.append(out2_ori)
        out_final.append(out3_ori)
        out_final.append(x_out[-1])

        # return tuple([x_out])

        # return x_out

        return tuple(out_final)

    def train(self, mode=True):
        super().train(mode)
        self.resnet.train(mode)
        self.vit.train(mode)
        self.p2t.train(mode)

        ####################################
        if mode and self.resnet.norm_eval:
            for m in self.resnet.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

###########################################################
if __name__ == '__main__':
    images = torch.randn(2, 3, 512, 512).cuda(1)
    model = Co_ResNetVit_V3(fusion_stage=[1, 2, 3, 4])
    model = model.cuda(1)
    out = model(images)
    print(out.shape)
#     # model = MixVisionTransformer(
#     #     in_channels=3,
#     #     embed_dims=64,
#     #     num_stages=4,
#     #     num_layers=[3, 4, 6, 3],
#     #     num_heads=[1, 2, 4, 8],
#     #     patch_sizes=[7, 3, 3, 3],
#     #     strides=[4, 2, 2, 2],
#     #     sr_ratios=[8, 4, 2, 1],
#     #     out_indices=(0, 1, 2, 3)
#     # )
#
# #     # model = ResNet(depth=50)
# #     # model = model.cuda(0)
# #     # res_layer = getattr(model, 'layer1')
# #     # print(res_layer)
# #     # out = model.layer1(images)
# #     # print(model.layer1)
# #     # x, hwshape = model.layers[0][0](images)
# #     # print(x.shape)
# #     # print(hwshape)
# #     # for block in model.layers[0][1]:
# #     #     x = block(x, hwshape)
# #     #     print(x.shape)
# #     # x = model.layers[0][2](x)
# #     # x_vit = nlc_to_nchw(x, hwshape)
# #     # print(x_vit.shape)
# #     # print(len(model.layers))
# #     # for i, layer in enumerate(model.layers):
# #     #     x, hw_shape = layer[0](input_vit)
# #     #     for block in layer[1]:
# #     #         x = block(x, hw_shape)
# #     #     x = layer[2](x)
# #     #     x_vit = nlc_to_nchw(x, hw_shape)
# # #     # # stage=getattr(model,"layer1")
# # #     #
# # #     # print(model.layer4(images).shape)
# # #
# # #
# # #
# # #
# # #
# # #
# # #  # outs = model.layer1(images)
# # # # #
# # # # #     # images = torch.randn(2, 1024, 768).cuda(0)
# # # # #     # model = VisionTransformer(img_size=(512, 512),
# # # # #     #              # patch_size=16,
# # # # #     #              # patch_pad='corner',
# # # # #     #              # in_channels=3,
# # # # #     #              # embed_dims=768,
# # # # #     #              num_layers=12,
# # # # #     #              # num_heads=12,
# # # # #     #              # mlp_ratio=4,
# # # # #     #              out_indices=(-1),
# # # # #     #              # qkv_bias=True,
# # # # #     #              # drop_rate=0.,
# # # # #     #              # attn_drop_rate=0.,
# # # # #     #              # drop_path_rate=0.,
# # # # #     #              with_cls_token=True,
# # # # #     #              output_cls_token=False,
# # # # #     #              with_patch_embed=False,
# # # # #     #              pretrained='pretrain/jx_vit_base_p16_224-80ecf9dd.pth')
# # #     model=Co_ResNetVit()
# # # #
# # #     model = model.cuda(0)
# # # #     # print(model(images)[0][1].shape)
# # #     out,x_vit_class,x_cnn,a = model(images)
# # #     print(x_vit_class.shape)
# # #     print(a)
# # # #
# # for i in range(3):
# #     print(outs[i].shape)
