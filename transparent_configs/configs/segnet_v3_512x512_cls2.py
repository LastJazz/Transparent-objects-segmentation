_base_ = [
    '../_base_/models/MultiSegnet_v3.py',
    '../_base_/datasets/transobjects_2.py', '../_base_/default_runtime.py',
    '../_base_/schedules/schedule_160k.py'
]
norm_cfg = dict(type='SyncBN', requires_grad=True)
crop_size = (512, 512)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size)
model = dict(
    data_preprocessor=data_preprocessor,
    decode_head=dict(num_classes=2)
)

# AdamW optimizer, no weight decay for position embedding & layer norm
# in backbone
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=0.00006, betas=(0.9, 0.999), weight_decay=0.001),
    clip_grad=dict(max_norm=32, norm_type=2),
    paramwise_cfg=dict(
        bypass_duplicate = True,
        custom_keys={
            # 'backbone,resnet':dict(lr_mult=0.5),
            # 'backbone.vit_block':dict(lr_mult=1.),
            'pos_embed': dict(decay_mult=0.),
            'cls_token': dict(decay_mult=0.),
            'norm': dict(decay_mult=10.)
        }))

param_scheduler = [
    dict(
        type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(
        type='PolyLR',
        eta_min=0.0,
        power=0.9,
        begin=1500,
        end=160000,
        by_epoch=False,
    )
]

# training schedule for 320k
train_cfg = dict(
    type='IterBasedTrainLoop', max_iters=160000, val_interval=4000)
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=4000),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))

# By default, models are trained on 8 GPUs with 2 images per GPU
train_dataloader = dict(batch_size=4, num_workers=4)
val_dataloader = dict(batch_size=1)
test_dataloader = dict(batch_size=1, num_workers=4)