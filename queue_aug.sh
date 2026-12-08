cd /workspace/emg2qwerty
GPU="trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=250 +trainer.gradient_clip_val=1.0"
declare -A MODEL=(
    [lstm]="model=rnnctc module.rnn_type=lstm"
      [rnn]="model=rnnctc module.rnn_type=rnn"
)
run () { python -m emg2qwerty.train $GPU "${@:2}" hydra.run.dir=logs/$1 2>&1 | tee logs/$1.log; }

for m in lstm rnn; do
	for a in base timewarp; do
		      t=$a; [ $a = base ] && t=log_spectrogram
		          run ${m}_${a}_e250 ${MODEL[$m]} transforms=$t
	done
done
