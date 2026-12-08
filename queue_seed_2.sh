cd /workspace/emg2qwerty
GPU="trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=250 +trainer.gradient_clip_val=1.0"
TDS="model=tds_conv_ctc"
LSTM="model=rnnctc module.rnn_type=lstm"
RNN="model=rnnctc module.rnn_type=rnn"

run () { python -m emg2qwerty.train $GPU "${@:2}" hydra.run.dir=logs/$1 2>&1 | tee -a logs/$1.log; }

run tds_coupled_warp_e250_s2        $TDS  transforms=coupled_warp seed=2
run lstm_coupled_warp_e250_s2       $LSTM transforms=coupled_warp seed=2
run tds_coupled_warp_floor_e250_s2  $TDS  transforms=coupled_warp_floor seed=2
