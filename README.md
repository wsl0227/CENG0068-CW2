# CENG0068 — Fundamentals of Data Science

## Coursework 2 · Experimental design and regression

[CENG0068_CW2.py](CENG0068_CW2.py) contains the full analysis and the coursework data. No separate input files are required.

| Question | Analysis | Where to find the results |
| --- | --- | --- |
| Q1.1 | Full factorial design | `Q1_1.csv` |
| Q1.2 | Central composite design | `Q1_2.csv` |
| Q2.1 and Q2.2 | Compare first- and second-order regression models for mRNA and dsRNA yields | `model_comparison.csv` and three plots per response |
| Q2.3 | Constrained numerical optimisation | `Q2_3_feasible_region.png` and the console summary |

## Run the analysis

Download the Python file and open a terminal in the folder containing it. With Python 3 installed, run the following commands.

```bash
python -m pip install numpy pandas matplotlib statsmodels patsy scipy
python CENG0068_CW2.py
```

The script creates an `outputs/` folder beside the Python file. If a plot window pauses execution, close it to continue. Running the script again overwrites files with the same names.

## Read the results

The model comparison table reports R², root mean squared error (RMSE) and five-fold cross-validation mean squared error (MSE). Compare the cross-validation MSE **within each response**. A lower value indicates smaller prediction errors on held-out observations.

For each response, the script saves an interaction plot, an actual-versus-predicted plot and a response surface. The final figure shows the feasible region for Q2.3. The numerical results and constraint check appear in the terminal.
