# Where's LArDo?

An interactive event display for finding neutrinos in a liquid argon TPC
(SBND), made for teaching. It runs in the browser, with nothing to install.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fjnicolas/WheresLArDo/blob/main/notebooks/EventDisplaySession.ipynb)

1. Open the link above and sign in with a Google account.
2. Choose **File → Save a copy in Drive** to keep your changes.
3. Run the cells from the top, and type the data password given in class.

For an exam on each event, use `lc.browse(f, exam=True)`.

## On your own computer

```bash
git clone https://github.com/fjnicolas/WheresLArDo.git
cd WheresLArDo
pip install -r requirements.txt jupyterlab
jupyter lab notebooks/EventDisplaySession.ipynb
```

## Contents

- `notebooks/`: the notebook, and the encrypted data in `.data/`
- `src/`: the code; detector constants are in `detector.py`
- `encrypt_data.sh`: encrypts the ROOT files in `notebooks/.data`
