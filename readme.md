# wgan-gp for oneshot sound generation

## motivation



## references

- biggest reference is [wavegan](https://github.com/chrisdonahue/wavegan).
- used [wgan-gp](https://github.com/EmilienDupont/wgan-gp) as a helper too.
- generative ai was used throught the project for coding.

## why not regular gan?

because:

1. wgan-gp loss will help track progress because audio is harder to evaluate than pictures.
2. wgan-gp was proved to avoid training stalls in wavegan ([paper](https://arxiv.org/pdf/1802.04208)).

## activate the python environment

in a terminal, activate the project's virtual environment:

```bash
source ~/pytorch-env/bin/activate
```

to make it available as a notebook kernel, install and register `ipykernel`:

```bash
python -m pip install ipykernel
python -m ipykernel install --user --name pytorch-env --display-name "python (pytorch-env)"
```

in vscode, open the notebook, select the kernel from the top-right menu, and choose `python (pytorch-env)`. to confirm the notebook is using the environment, run:

```python
import sys
print(sys.executable)
```

## how to run?

to test if cuda gpu is working:

```bash
python -c "import torch; print('cuda:', torch.cuda.is_available(), '| gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available')"
```

## generate and listen to kicks

the repository includes pretrained generator weights in `pretrained/kick_generator.pt`, so you can run the app without training or a cuda gpu. from the project folder, activate the python environment and start the app:

```bash
source ~/pytorch-env/bin/activate
python kick_app.py
```

open [http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser. click **generate kick** to create and play a new sample. use **download wav** to save it. the app loads the latest checkpoint when it starts; restart the app after training a newer checkpoint. stop the server with `ctrl+c`.

the app uses the bundled pretrained model when there are no checkpoints in `runs/kick_wgan/`. if you train your own model, its latest checkpoint in that folder is used instead. audio generation runs on cuda when available and otherwise falls back to cpu.
