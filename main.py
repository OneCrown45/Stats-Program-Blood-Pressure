from scipy import stats
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# --- Read data and Separate groups ---

df = pd.read_csv("blood_pressure.csv")
program_a = df[df["Program"] == "A"]["Reduction"]
program_b = df[df["Program"] == "B"]["Reduction"]


# -- Plots ---

def show_plot(choice):
    """Display an individual plot based on the user's menu choice."""
    if choice == "1":
        # Histogram of Program A (Dietary)
        plt.figure(figsize=(6, 4))
        plt.hist(program_a, bins=6, color="skyblue", edgecolor="black")
        plt.title("Histogram of Program A (Dietary)")
        plt.xlabel("Systolic BP Reduction (mmHg)")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()

    elif choice == "2":
        # Histogram of Program B (Exercise)
        plt.figure(figsize=(6, 4))
        plt.hist(program_b, bins=6, color="lightgreen", edgecolor="black")
        plt.title("Histogram of Program B (Exercise)")
        plt.xlabel("Systolic BP Reduction (mmHg)")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()

    elif choice == "3":
        # Normal Probability (Q-Q) Plots for Program A and Program B
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        stats.probplot(program_a, dist="norm", plot=axes[0])
        axes[0].set_title("Q-Q Plot: Program A (Dietary)")

        stats.probplot(program_b, dist="norm", plot=axes[1])
        axes[1].set_title("Q-Q Plot: Program B (Exercise)")

        plt.tight_layout()
        plt.show()

    elif choice == "4":
        # Side-by-Side Boxplots comparing Program A and Program B
        plt.figure(figsize=(6, 5))
        plt.boxplot([program_a, program_b], labels=["Program A (Dietary)", "Program B (Exercise)"])
        plt.title("Comparison of Systolic Blood Pressure Reduction")
        plt.ylabel("Systolic BP Reduction (mmHg)")
        plt.tight_layout()
        plt.show()


# Only run the interactive menu when main.py is executed directly (so test.py doesn't hang on input())
if __name__ == "__main__":
    while True:
        print("\n--- Graph Menu ---")
        print("1. Histogram - Program A (Dietary)")
        print("2. Histogram - Program B (Exercise)")
        print("3. Normal Probability (Q-Q) Plots")
        print("4. Side-by-Side Boxplots")
        print("5. Exit Menu and Continue Analysis")

        choice = input("Select an option (1-5): ").strip()

        if choice in ("1", "2", "3", "4"):
            show_plot(choice)
        elif choice == "5":
            print("Exiting graph menu...\n")
            break
        else:
            print("Invalid option. Please enter a number from 1 to 5.")


# --- Clean outliers ---

#
# Assessment of Plots & Outlier Decision:
# - Program A follows an approximately normal distribution with no extreme outliers.
# - Program B has a severe upper outlier at 35 mmHg (clearly visible in the histogram,
#   Q-Q plot, and boxplot), whereas all other observations in Program B lie between 6 and 15 mmHg.
# - Using the 1.5 * IQR rule on Program B (Q1 = 8.0, Q3 = 12.0, IQR = 4.0, upper fence = 18.0),
#   the value 35 mmHg is far outside the expected range and likely represents a data entry error
#   or extreme anomaly that heavily skews the sample mean and variance.
# - Decision: Remove outliers (specifically 35 mmHg from Program B) before further analysis.
#

q1_a, q3_a = np.percentile(program_a, [25, 75])
iqr_a = q3_a - q1_a
program_a_clean = program_a[(program_a >= q1_a - 1.5 * iqr_a) & (program_a <= q3_a + 1.5 * iqr_a)]

q1_b, q3_b = np.percentile(program_b, [25, 75])
iqr_b = q3_b - q1_b
program_b_clean = program_b[(program_b >= q1_b - 1.5 * iqr_b) & (program_b <= q3_b + 1.5 * iqr_b)]

remove_outliers = True

print("--- Outliers ---")
print()
print(f"Remove Outliers: {remove_outliers}")
print()


# --- Descriptive Statistics ---

mean_a = program_a_clean.mean()
median_a = program_a_clean.median()
var_a = program_a_clean.var(ddof=1)
std_a = program_a_clean.std(ddof=1)

mean_b = program_b_clean.mean()
median_b = program_b_clean.median()
var_b = program_b_clean.var(ddof=1)
std_b = program_b_clean.std(ddof=1)

print("--- Descriptive Statistics ---")
print()
print("Program A")
print(f"  Mean: {mean_a:.2f}")
print(f"  Median: {median_a:.2f}")
print(f"  Variance: {var_a:.2f}")
print(f"  Standard Deviation: {std_a:.2f}")
print("Program B")
print(f"  Mean: {mean_b:.2f}")
print(f"  Median: {median_b:.2f}")
print(f"  Variance: {var_b:.2f}")
print(f"  Standard Deviation: {std_b:.2f}")
print()


# --- Hypothesis Test ---

#
# Formulate the hypothesis here:
# Let mu_A be the true population mean systolic blood pressure reduction for Program A (Dietary),
# and mu_B be the true population mean systolic blood pressure reduction for Program B (Exercise).
#
#   Null Hypothesis (H0): mu_A = mu_B (The two programs have the same mean reduction in systolic BP)
#   Alternative Hypothesis (Ha): mu_A != mu_B (The two programs have different mean reductions in systolic BP)
#   Significance level: alpha = 0.05
#
# Explain your test choice here:
# After removing the single extreme outlier (35 mmHg) from Program B, the Q-Q plots and histograms
# for both Program A (n = 20) and Program B (n = 20) align closely with a normal distribution.
# Because the normality assumption is reasonable and we do not assume equal population variances
# (sample variances are 10.59 vs. 6.12), a Welch two-sample t-test is appropriate.
#

t_stat, p_val = stats.ttest_ind(program_a_clean, program_b_clean, equal_var=False)
alpha = 0.05
accept_null = bool(p_val >= alpha)

print("--- Hypothesis Test ---")
print()
print("Test: Welch t-test")
print(f"t|U = {t_stat:.2f}")
print(f"p = {p_val:.2f}")
print(f"Accept Null-Hypothesis: {accept_null}")


# --- Conclusion ---

#
# Explain your test outcome here:
# Because p = 0.00000070 (0.00 when rounded to two decimal places) is well below our significance
# level of alpha = 0.05, we reject the null hypothesis (Accept Null-Hypothesis: False).
#
# Practical Interpretation:
# There is statistically significant evidence that the two lifestyle intervention programs lead to
# different reductions in systolic blood pressure after eight weeks. Specifically, Program A
# (Dietary intervention, mean = 15.80 mmHg) produces a significantly greater average reduction in
# systolic blood pressure than Program B (Exercise intervention, mean = 10.30 mmHg).
#