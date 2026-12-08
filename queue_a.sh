cd /workspace/emg2qwerty
GPU="trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=250 +trainer.gradient_clip_val=1.0"
LSTM="model=rnnctc module.rnn_type=lstm"
TDS="model=tds_conv_ctc"
run () { python -m emg2qwerty.train $GPU "${@:2}" hydra.run.dir=logs/$1 2>&1 | tee -a logs/$1.log; }
run lstm_warp_gain_e250           $LSTM transforms=warp_gain
run lstm_coupled_warp_e250        $LSTM transforms=coupled_warp
run lstm_coupled_warp_floor_e250  $LSTM transforms=coupled_warp_floor
