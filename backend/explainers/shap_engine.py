import shap
import xgboost
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io, base64

feature_names = [
    "Traffic Volume", "Average Speed", "Travel Time Index",
    "Road Capacity Utilization", "Incident Reports", "Environmental Impact",
    "Hour", "Day", "Month"
]

_explainer = None

def _get_explainer(model):
    global _explainer
    if _explainer is None:
        _explainer = shap.TreeExplainer(model)
    return _explainer

def generate_explanation(model, features):
    explainer = _get_explainer(model)
    shap_values = explainer.shap_values(features)

    plt.figure()
    shap.waterfall_plot(shap.Explanation(values=shap_values[0], base_values=explainer.expected_value, data=features[0], feature_names=feature_names), show=False)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close()
    buf.seek(0)
    waterfall_b64 = base64.b64encode(buf.read()).decode()

    plt.figure()
    shap.summary_plot(shap_values, features, feature_names=feature_names, plot_type="bar", show=False)
    buf2 = io.BytesIO()
    plt.savefig(buf2, format='png', bbox_inches='tight')
    plt.close()
    buf2.seek(0)
    bar_b64 = base64.b64encode(buf2.read()).decode()

    return waterfall_b64, bar_b64

def explain_strategy_improvement(model, base_features, new_features):
    explainer = _get_explainer(model)
    shap_base = explainer.shap_values(base_features.reshape(1, -1))[0]
    shap_new = explainer.shap_values(new_features.reshape(1, -1))[0]
    delta = shap_new - shap_base
    contributions = [{"feature": feature_names[i], "contribution": round(float(delta[i]), 2)}
                     for i in range(len(delta))]
    contributions.sort(key=lambda x: abs(x["contribution"]), reverse=True)
    return {
        "base_congestion": round(float(model.predict(base_features.reshape(1, -1))[0]), 2),
        "new_congestion": round(float(model.predict(new_features.reshape(1, -1))[0]), 2),
        "improvement_breakdown": contributions
    }
