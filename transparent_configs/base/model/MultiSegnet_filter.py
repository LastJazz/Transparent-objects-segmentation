norm_cfg = dict(type='SyncBN', requires_grad=True)
ham_norm_cfg = dict(type='GN', num_groups=32, requires_grad=True)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255)
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    # pretrained=checkpoint,
    backbone=dict(
        type='Co_ResNetVit_V3',
        fusion_stage=[1,2,3,4],),
    decode_head=dict(
        type='LightHamHead',
        in_channels=[128, 320, 512],
        # in_channels=[96, 240, 384],
        in_index=[1, 2, 3],
        channels =512,
        ham_channels=384,
        # channels=1024,
        # ham_channels=1024,
        dropout_ratio=0.1,
        num_classes=150,
        norm_cfg=ham_norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
        ham_kwargs=dict(
            MD_S=1,
            MD_R=16,
            train_steps=6,
            eval_steps=7,
            inv_t=100,
            rand_init=True)),

    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))