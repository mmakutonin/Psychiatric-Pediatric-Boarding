from io import TextIOWrapper
import os
import pickle
from datetime import datetime
from sklearn.metrics import accuracy_score, roc_curve, classification_report, roc_auc_score, RocCurveDisplay
from statsmodels.discrete.discrete_model import L1BinaryResultsWrapper
from scipy.stats import chi2, norm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# loads a pickled file using a relative path from the ../data/ directory.
def load_file(data_path):
    with open('./pickled_data/' + data_path, "rb") as input_file:
        return pickle.load(input_file)

# saves a Python object to a pickled file using a relative path from the ../data/ directory.
def pickle_file(data_path, python_obj):
    with open('./pickled_data/' + data_path, 'wb') as pickle_file:
        pickle.dump(python_obj, pickle_file, protocol=pickle.DEFAULT_PROTOCOL)

# prints to file tracking dropped patients.
def print_to_drop(print_string):
    with open(f"./data/dropped_patients.txt", 'a') as f:
        f.write(print_string + " \n")
        
# prints operation start dialogue
def starting_run(operation_name=''):
    print('Starting ' + operation_name + ' ' + str(datetime.now().time()))

# prints operation completion dialogue
def finished_run(operation_name=''):
    print('Finished ' + operation_name + ' ' + str(datetime.now().time()))

# reports model accuracy, AUC, and HL p-value
def evaluate_model(target, model_predictions, n_groups=2):
    return [
        *auc_calc(target, model_predictions),
        f"Model Accuracy: {model_accuracy(target, model_predictions)}",
        # f"Hosmer-Lemeshow Statistics: {hl_test(target, model_predictions, n_groups)}",
        classification_report(target, model_predictions.round())
    ]

def print_logit_results(fitted_model: L1BinaryResultsWrapper, outputfile: TextIOWrapper):
    pvalue_original_name = 'P>|z|' if 'P>|z|' in fitted_model.summary2().tables[1].columns else 'P>|t|'
    summary = fitted_model.summary2().tables[1].sort_values([pvalue_original_name, 'Coef.'])
    summary["Coef. CI"] = [norm.interval(confidence=0.95, loc=0, scale=item[1])[1] for item in summary['Std.Err.'].items()]
    summary["Odds Ratio of ____ (95% CI)"] = summary.apply(
        lambda row: f"{round(np.exp(row['Coef.']), 2)} ({round(np.exp(row['Coef.'])-np.exp(row['Coef. CI']), 2)}-{round(np.exp(row['Coef.'])+np.exp(row['Coef. CI']), 2)})",
        axis=1
    )
    # Cleaning up summary output cols:
    summary["P-value"] = summary[pvalue_original_name]
    output_summary = summary[["Odds Ratio of ____ (95% CI)", "P-value"]].round(5).applymap(
        lambda cell: "< 0.00001" if cell == 0.0 else cell
    )
    outputfile.write(str(output_summary))

def print_model_eval(outcome, auc, auc_graph, accuracy, train_accuracy, confusion_matrix, fitted_model):
    with open(f"./data/ML Algorithm Evaluations/{outcome} Evaluation.txt", "w") as f:
        f.write("***********************************\n")
        f.write(f"{outcome} Calculation\n")
        f.write("***********************************\n")
        f.write(f"{auc}\n")
        f.write(f"{accuracy}\n")
        f.write(f"On Training Data, {train_accuracy}\n")
        f.write(f"{confusion_matrix}\n")
        print_logit_results(fitted_model, f)
    auc_graph.plot()
    plt.savefig(f"./data/figures/{outcome} Stepwise Logreg AUC.png")
    plt.close()

def auc_calc(target, model_predictions):
    fpr, tpr, thresholds = roc_curve(target,model_predictions)
    auc = roc_auc_score(target, model_predictions)
    roc_graph = RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=auc)
    return [
        f"Area under the curve (AUC): {auc}",
        roc_graph
    ]

def model_accuracy(target, model_predictions, threshold = 0.5):
    return round(accuracy_score(model_predictions.apply(lambda x: x >=threshold),target), 2)

def hl_test(target, model_predictions, n_groups):
    # groups rows into evenly divided percentiles
    groups = pd.cut(
        model_predictions,
        np.percentile(model_predictions,[100/n_groups*i for i in range(n_groups+1)]),
        labels=False,
        include_lowest=True
    )
    # sums and means for model predictions and real values
    hl_data = pd.DataFrame({
        "pihat": model_predictions,
        "pihat_inv": 1-model_predictions,
        "group": groups,
        "target": target,
        "target_inv": 1 - target
        }).groupby("group").agg(["sum", "mean"])
    hl_data = pd.DataFrame({
        "expected events": hl_data[("pihat", "mean")] * hl_data[("pihat", "sum")],
        "expected non-events": hl_data[("pihat_inv", "mean")] * hl_data[("pihat_inv", "sum")],
        "observed events": hl_data[("target", "sum")],
        "observed non-events": hl_data[("target_inv", "sum")]
    })
    # calculated using sum((obs - expected)^2/expected + (non_obs - non_expected)^2/non_expected)
    hl_statistic = (
        (hl_data["observed events"]-hl_data["expected events"])**2/hl_data["expected events"] + \
        (hl_data["observed non-events"]-hl_data["expected non-events"])**2/hl_data["expected non-events"]
    ).sum()
    chi2_stat = chi2.cdf(hl_statistic,n_groups-2)
    return f"chi2 statistic: {round(chi2_stat,2)}, p: {round(1-chi2_stat,2)}"