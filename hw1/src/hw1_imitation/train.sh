uv run train.py \
--data-dir /Users/sidwat/source/deeprl/deeprl_homework_spring2026/hw1/data \
--policy-type mse \
--flow-num-steps 10 \
--chunk-size 10 \
--batch-size 128 \
--lr 0.0003 \
--weight-decay 0.0 \
--hidden-dims 256 256 256 \
--num-epochs 400 \
--eval-interval 5000 \
--num-video-episodes 5 \
--video-size 256 256 \
--log-interval 100 \
--seed 42 \
--wandb-project imitation_learning_hw1 \
--exp-name trial1_starter \


# │ --data-dir PATH     The path to download the Push-T dataset to. (default: data)                                                │
# │ --policy-type {mse,flow}                                                                                                       │
# │                     The policy type -- either MSE or flow. (default: mse)                                                      │
# │ --flow-num-steps INT                                                                                                           │
# │                     The number of denoising steps to use for the flow policy (has no effect for the MSE policy). (default: 10) │
# │ --chunk-size INT    The action chunk size. (default: 8)                                                                        │
# │ --batch-size INT    (default: 128)                                                                                             │
# │ --lr FLOAT          (default: 0.0003)                                                                                          │
# │ --weight-decay FLOAT                                                                                                           │
# │                     (default: 0.0)                                                                                             │
# │ --hidden-dims [INT [INT ...]]                                                                                                  │
# │                     (default: 256 256 256)                                                                                     │
# │ --num-epochs INT    The number of epochs to train for. (default: 400)                                                          │
# │ --eval-interval INT                                                                                                            │
# │                     How often to run evaluation, measured in training steps. (default: 10000)                                  │
# │ --num-video-episodes INT                                                                                                       │
# │                     How often to run evaluation, measured in training steps. (default: 5)                                      │
# │ --video-size INT INT                                                                                                           │
# │                     How often to run evaluation, measured in training steps. (default: 256 256)                                │
# │ --log-interval INT  How often to log training metrics, measured in training steps. (default: 100)                              │
# │ --seed INT          Random seed. (default: 42)                                                                                 │
# │ --wandb-project STR                                                                                                            │
# │                     WandB project name. (default: hw1-imitation)                                                               │
# │ --exp-name {None}|STR                                                                                                          │
# │                     Experiment name suffix for logging and WandB. (default: None)  