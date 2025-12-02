import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

st.set_page_config(page_title="Histogram Distribution Fitting App", layout="wide")

st.title("📊 Histogram Fitting WebApp (Streamlit)")
st.write("This tool allows you to load numerical data and fit it to various statistical distributions.")


st.header("1. Data Input")

tab1, tab2 = st.tabs(["✏️ Manual Input", "📁 Upload CSV"])

data = None

with tab1:
    manual_input = st.text_area(
        "Enter numbers separated by spaces, commas, or newlines:",
        height=150,
        placeholder="e.g. 1.2, 3, 4.5, 6.7 ..."
    )
    if manual_input.strip():
        try:
            data = np.array([float(x) for x in manual_input.replace(",", " ").split()])
            st.success(f"Loaded {len(data)} data points.")
        except:
            st.error("Could not parse the numbers. Ensure they are valid floats.")

with tab2:
    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            st.write("Preview:", df.head())
            col = st.selectbox("Select column:", df.columns)
            data = df[col].dropna().astype(float).values
            st.success(f"Loaded {len(data)} data points from CSV.")
        except Exception as e:
            st.error(f"Error reading CSV: {e}")

if data is None:
    st.warning("Please provide data above.")
    st.stop()

# -------------------------
# Available Distributions
# -------------------------

DISTRIBUTIONS = {
    "Normal (norm)": stats.norm,
    "Log-Normal (lognorm)": stats.lognorm,
    "Gamma (gamma)": stats.gamma,
    "Weibull min (weibull_min)": stats.weibull_min,
    "Weibull max (weibull_max)": stats.weibull_max,
    "Beta (beta)": stats.beta,
    "Exponential (expon)": stats.expon,
    "Chi-Square (chi2)": stats.chi2,
    "Pareto (pareto)": stats.pareto,
    "Logistic (logistic)": stats.logistic,
    "Uniform (uniform)": stats.uniform
}

st.header("2. Choose Distribution")
dist_name = st.selectbox("Select a distribution to fit:", list(DISTRIBUTIONS.keys()))
dist = DISTRIBUTIONS[dist_name]

# -------------------------
# Fit parameters
# -------------------------

st.header("3. Automatic Fitting")
params = dist.fit(data)
st.success(f"Fitted parameters: {params}")

# Separate parameters
if len(params) == 2:
    # loc, scale
    shapes = []
    loc, scale = params
else:
    shapes = params[:-2]
    loc = params[-2]
    scale = params[-1]

# Goodness of fit metrics
# Histogram for comparison
hist_y, hist_x = np.histogram(data, bins=40, density=True)
x_plot = np.linspace(min(data), max(data), 500)
pdf = dist.pdf(x_plot, *shapes, loc=loc, scale=scale)

# Mean-squared error between histogram midpoints & pdf
bin_centers = (hist_x[:-1] + hist_x[1:]) / 2
pdf_hist_centers = dist.pdf(bin_centers, *shapes, loc=loc, scale=scale)
mse = np.mean((hist_y - pdf_hist_centers)**2)

max_error = np.max(np.abs(hist_y - pdf_hist_centers))

ks_stat, ks_p = stats.kstest(data, dist.cdf, args=params)



st.write(f"**MSE (hist vs PDF)**: `{mse:.6f}`")
st.write(f"**KS-test p-value**: `{ks_p:.6f}`")
st.write(f"**Max Error (hist vs PDF)**: `{max_error:.6f}`")

# -------------------------
# Plot (Auto fit)
# -------------------------

st.header("4. Fit Visualization")

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(data, bins=40, density=True, alpha=0.4)
ax.plot(x_plot, pdf, linewidth=2)
ax.set_title(f"Histogram + Fitted {dist_name} PDF")
st.pyplot(fig)

# -------------------------
# Manual Fitting Controls
# -------------------------

st.header("5. Manual Fitting (Adjust Sliders)")

expander = st.expander("🔧 Manual controls")
with expander:
    manual_params = []

    # Shape parameters (if any)
    for i, shp in enumerate(shapes):
        new_shp = st.slider(
            f"Shape parameter {i+1}",
            min_value=max(0.01, shp * 0.1),
            max_value=shp * 5,
            value=shp
        )
        manual_params.append(new_shp)

    # loc
    new_loc = st.slider(
        "loc",
        min_value=float(min(data) - np.std(data)),
        max_value=float(max(data) + np.std(data)),
        value=float(loc)
    )
    # scale
    new_scale = st.slider(
        "scale",
        min_value=max(0.001, scale * 0.1),
        max_value=scale * 5,
        value=float(scale)
    )

    manual_params.extend([new_loc, new_scale])

    # Plot manual version
    manual_pdf = dist.pdf(x_plot, *manual_params)

    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.hist(data, bins=40, density=True, alpha=0.4)
    ax2.plot(x_plot, manual_pdf, linewidth=2)
    ax2.set_title(f"Histogram + MANUAL {dist_name} PDF")
    st.pyplot(fig2)

st.info("App completed. Adjust sliders or change distribution to explore different fits!")
