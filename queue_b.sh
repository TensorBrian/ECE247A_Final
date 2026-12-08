cd /workspace/emg2qwerty
GPU="trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=250 +trainer.gradient_clip_val=1.0"
LSTM="model=rnnctc module.rnn_type=lstm"
TDS="model=tds_conv_ctc"
run () { python -m emg2qwerty.train $GPU "${@:2}" hydra.run.dir=logs/$1 2>&1 | tee -a logs/$1.log; }
run tds_coupled_warp_e250         $TDS  transforms=coupled_warp
run tds_coupled_warp_floor_e250   $TDS  transforms=coupled_warp_floor
run lstm_gain_e250_clip           $LSTM transforms=gain
run tds_gain_e250_clip            $TDS  transforms=gain
