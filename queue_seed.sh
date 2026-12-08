cd /workspace/emg2qwerty
GPU="trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=250 +trainer.gradient_clip_val=1.0"
TDS="model=tds_conv_ctc"
LSTM="model=rnnctc module.rnn_type=lstm"
RNN="model=rnnctc module.rnn_type=rnn"

run () { python -m emg2qwerty.train $GPU "${@:2}" hydra.run.dir=logs/$1 2>&1 | tee -a logs/$1.log; }

# 1. resume the interrupted seed-1 run (default seed, same folder name)
 run lstm_warp_gain_e250        $LSTM transforms=warp_gain
# # 2. time-warp-only ablation
 run lstm_timewarp_e250         $LSTM transforms=timewarp
 run tds_timewarp_e250          $TDS  transforms=timewarp
 run lstm_timewarp_e250_s2      $LSTM transforms=timewarp seed=2
 run tds_timewarp_e250_s2       $TDS  transforms=timewarp seed=2
# # 3. optional
 run rnn_warp_gain_e250         $RNN  transforms=warp_gain
 run rnn_warp_gain_e250_s2      $RNN  transforms=warp_gain seed=2
