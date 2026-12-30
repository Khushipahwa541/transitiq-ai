# Interview Learning Lab (Hinglish)
Open the .ipynb file in this folder with JupyterLab. The complete project ZIP is required: the notebook imports the existing project modules and uses its bundled trusted artifacts. No internet API or paid key is required for the notebook.
    
1. Extract the ZIP and enter the project root in Terminal / PowerShell.
2. Create an environment: `python -m venv .venv`
3. Activate: Windows `.venv\Scripts\activate`; Linux/macOS `source .venv/bin/activate`.
4. Install: `python -m pip install -r requirements.txt -r notebooks/requirements-notebook.txt`.
5. Launch: `python -m jupyterlab`; open the notebook, select the Python environment, then Run All.
    
The notebook trains in memory; it does not overwrite the application's model or metrics. Saved outputs are from a local validation run, not proof of production performance. Re-run and record your own experiments. If using Google Colab, upload/extract the entire archive, install the same dependencies and change the working directory to the project root before running.
    
Recommended: read each Hinglish Markdown cell, predict the output, run the next code cell, then answer the interview exercises without AI. A trained model artifact uses pickle/joblib: only load artifacts you trust. Keep actual datasets, credentials and user records out of public repositories unless authorized.
