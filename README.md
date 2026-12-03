# Prism-Spectroscopy-Data-Analysis
Data analysis on minimum angle of deviation for a glass prism, in order to see the relationship between refractive indices and wavelengths. A residuals graph is also plotted from a linearised Cauchy fit and statistical analysis such as R-squared, chi-squared and reduced chi-squared are calculated. This done for the full data set and w/out anomalies


#CODE ANALYSIS OF THE PRISOM SPECTROSCOPY EXPERIMENT TO UTILISE THE WEIGHTED LEAST-SQUARES METHOD FOR CAUCHY LINEARISATION


import numpy as np
import matplotlib.pyplot as plt

# COLOUR PALETTE AND GRAPH STYLE

STEEL_BLUE = "#4682B4"
BLACK = "#000000"
MAGENTA = "#FF00FF"
CYAN = "#00FFFF"
GREY = "#808080"
DARK_PINK = "#C71585"
PURPLE = "#800080"
PALE_BLUE = "#A7C7E7"
PALE_PINK = "#F4B6C2"
LIGHT_GREY = "#D3D3D3"

plt.rcParams.update({
    "text.color": BLACK,
    "axes.labelcolor": BLACK,
    "axes.edgecolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "font.size": 10
})


def style_axes(ax):
    for spine in ax.spines.values():
        spine.set_color(BLACK)

    ax.tick_params(axis="both", colors=BLACK)
    ax.xaxis.label.set_color(BLACK)
    ax.yaxis.label.set_color(BLACK)
    ax.title.set_color(BLACK)
    

#RAW EXPERIMENTAL DATA

# Format: (degrees, arcminutes, arcseconds)

raw_readings = {
    706.5: [
        (169, 4, 30), (169, 6, 30), (166, 20, 0),
        (167, 3, 0), (170, 32, 0), (167, 49, 0),
        (168, 40, 0), (167, 33, 30), (166, 56, 0),
        (163, 56, 30)
    ],

    667.8: [
        (160, 48, 0), (163, 55, 0), (166, 41, 0),
        (166, 55, 0), (165, 24, 30), (166, 23, 0),
        (164, 40, 30), (166, 13, 30), (166, 2, 30),
        (165, 59, 30)
    ],

    587.6: [
        (165, 14, 0), (165, 5, 0), (165, 30, 0),
        (164, 57, 30), (164, 29, 30), (163, 47, 0),
        (168, 37, 0), (166, 19, 0), (166, 0, 0),
        (165, 58, 0)
    ],

    501.5: [
        (166, 30, 30), (166, 21, 0), (167, 42, 0),
        (166, 40, 30), (166, 41, 0), (167, 4, 30),
        (167, 1, 30), (166, 58, 30), (167, 1, 30),
        (166, 6, 30)
    ],

    492.2: [
        (167, 0, 30), (166, 20, 30), (167, 0, 30),
        (165, 46, 30), (166, 7, 0), (167, 57, 0),
        (168, 0, 0), (167, 27, 0), (168, 4, 0),
        (168, 4, 0)
    ],

    471.3: [
        (167, 40, 0), (167, 50, 0), (168, 34, 30),
        (166, 48, 0), (168, 21, 30), (167, 57, 0),
        (167, 46, 30), (168, 5, 0), (167, 53, 0),
        (167, 56, 0)
    ],

    447.1: [
        (169, 15, 0), (169, 20, 0), (168, 40, 0),
        (168, 43, 30), (168, 40, 0), (169, 10, 0),
        (168, 7, 30), (169, 5, 0), (168, 57, 0),
        (169, 31, 0)
    ]
}


#ANGLE CONVERSION AND MINIMUM DEVIATION

def dms_to_degrees(dms):
    degrees, minutes, seconds = dms
    return degrees + minutes / 60 + seconds / 3600


# Direct-ray reference reading
direct_reference_deg = 140 + 41 / 60 + 30 / 3600

# Prism apex angle
A_deg = 60
A_rad = np.radians(A_deg)

wavelengths = np.array(sorted(raw_readings.keys()))

all_angles = {}
all_deviations = {}

for wavelength in wavelengths:

    angles_deg = np.array([
        dms_to_degrees(reading)
        for reading in raw_readings[wavelength]
    ])

    deviations_deg = np.abs(
        angles_deg - direct_reference_deg
    )

    all_angles[wavelength] = angles_deg
    all_deviations[wavelength] = np.radians(deviations_deg)


#UNCERTAINTY CALCULATIONS

# Vernier uncertainty limit: +/- 30 arcseconds
# Assuming a rectangular probability distribution

vernier_limit_arcsec = 30

u_vernier_arcsec = vernier_limit_arcsec / np.sqrt(3)

u_vernier_rad = np.radians(
    u_vernier_arcsec / 3600
)

# Ten prism readings and one shared direct-ray reference
N = 10

# Independent prism reading uncertainty averaged over N readings
# Shared reference uncertainty does NOT reduce with N

u_D_apparatus = np.sqrt(
    u_vernier_rad**2 +
    (u_vernier_rad**2 / N)
)


#CALCULATE MEAN DEVIATION, STANDARD DEVIATION AND SEM

mean_deviation = []
sd_deviation = []
sem_deviation = []
total_u_deviation = []

for wavelength in wavelengths:

    deviations = all_deviations[wavelength]

    mean_D = np.mean(deviations)
    sd_D = np.std(deviations, ddof=1)
    sem_D = sd_D / np.sqrt(len(deviations))

    total_u_D = np.sqrt(
        sem_D**2 + u_D_apparatus**2
    )

    mean_deviation.append(mean_D)
    sd_deviation.append(sd_D)
    sem_deviation.append(sem_D)
    total_u_deviation.append(total_u_D)


mean_deviation = np.array(mean_deviation)
sd_deviation = np.array(sd_deviation)
sem_deviation = np.array(sem_deviation)
total_u_deviation = np.array(total_u_deviation)


#CALCULATE REFRACTIVE INDEX AND UNCERTAINTY

# Prism equation:
# n = sin((A + Dmin)/2) / sin(A/2)

refractive_index = (
    np.sin((A_rad + mean_deviation) / 2)
    / np.sin(A_rad / 2)
)

# Propagation of uncertainty in Dmin
# Angles are in radians

dn_dD = (
    np.cos((A_rad + mean_deviation) / 2)
    / (2 * np.sin(A_rad / 2))
)

uncertainty_n = np.abs(dn_dD) * total_u_deviation

# Apparatus-only contribution to uncertainty in n
uncertainty_n_apparatus = (
    np.abs(dn_dD) * u_D_apparatus
)

#CALCULATE CAUCHY LINEARISATION

# Cauchy equation:
# n = A + B/lambda^2

# Convert wavelength into micrometres first.
# x = 1/lambda^2, with units micrometres^-2.

wavelength_um = wavelengths / 1000

x = 1 / wavelength_um**2
y = refractive_index
sigma = uncertainty_n

# The anomalous wavelength is investigated separately.
anomalous_wavelength = 706.5

mask_without_anomaly = wavelengths != anomalous_wavelength


#WEIGHTED LEAST-SQUARES FITTING FUNCTION

def weighted_cauchy_fit(x_data, y_data, uncertainties):

    # Model: y = intercept + gradient*x

    design_matrix = np.column_stack((
        np.ones(len(x_data)),
        x_data
    ))

    # Divide each row by its uncertainty.
    # This is equivalent to inverse-variance weighting

    weighted_matrix = (
        design_matrix / uncertainties[:, None]
    )

    weighted_y = y_data / uncertainties

    coefficients, _, _, _ = np.linalg.lstsq(
        weighted_matrix,
        weighted_y,
        rcond=None
    )

    intercept, gradient = coefficients

    fitted_values = (
        intercept + gradient * x_data
    )

    residuals = y_data - fitted_values

    # Ordinary R-squared
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum(
        (y_data - np.mean(y_data))**2
    )

    r_squared = 1 - ss_res / ss_tot

    # Chi-squared
    chi_squared = np.sum(
        (residuals / uncertainties)**2
    )

    degrees_of_freedom = len(x_data) - 2

    reduced_chi_squared = (
        chi_squared / degrees_of_freedom
    )

    return (
        intercept,
        gradient,
        fitted_values,
        residuals,
        r_squared,
        chi_squared,
        reduced_chi_squared
    )


# Fit using all seven wavelengths
fit_all = weighted_cauchy_fit(
    x,
    y,
    sigma
)

A_all, B_all = fit_all[0], fit_all[1]

# Fit excluding 706.5 nm
fit_no_anomaly = weighted_cauchy_fit(
    x[mask_without_anomaly],
    y[mask_without_anomaly],
    sigma[mask_without_anomaly]
)

A_no, B_no = fit_no_anomaly[0], fit_no_anomaly[1]


#SORT X-VALUES BEFORE DRAWING BOTH FITTED LINES

# This ensures the line is drawn from low x to high x.
# Both fits use the SAME x-axis range.

x_line = np.linspace(
    np.min(x),
    np.max(x),
    300
)

y_line_all = A_all + B_all * x_line
y_line_no = A_no + B_no * x_line


#PRINT SUMMARY OF EXPERIMENTAL RESULTS

print("\nEXPERIMENTAL RESULTS")
print("=" * 85)

print(
    f"{'Wavelength/nm':>14} "
    f"{'Mean D/rad':>14} "
    f"{'SD/rad':>12} "
    f"{'SEM/rad':>12} "
    f"{'n':>12} "
    f"{'u(n)':>12}"
)

for i, wavelength in enumerate(wavelengths):

    print(
        f"{wavelength:14.1f} "
        f"{mean_deviation[i]:14.6f} "
        f"{sd_deviation[i]:12.6f} "
        f"{sem_deviation[i]:12.6f} "
        f"{refractive_index[i]:12.6f} "
        f"{uncertainty_n[i]:12.6f}"
    )

#PRINT INDIVIDUAL READING ANOMALY SCREENING


print("\nINDIVIDUAL READING SCREENING")
print("=" * 60)

for wavelength in wavelengths:

    angles = all_angles[wavelength]

    mean_angle = np.mean(angles)
    sd_angle = np.std(angles, ddof=1)

    z_scores = (
        angles - mean_angle
    ) / sd_angle

    for i, z in enumerate(z_scores):

        if abs(z) >= 2:

            print(
                f"{wavelength} nm, "
                f"reading {i+1}: "
                f"z = {z:.3f}"
            )


#PRINT CAUCHY FIT RESULTS

print("\nCAUCHY LINEARISATION RESULTS")
print("=" * 60)

print("\nALL SEVEN WAVELENGTHS")
print(f"Intercept A = {A_all:.6f}")
print(f"Gradient B = {B_all:.6f} micrometres^2")
print(f"R-squared = {fit_all[4]:.6f}")
print(f"Chi-squared = {fit_all[5]:.4f}")
print(f"Reduced chi-squared = {fit_all[6]:.4f}")

print("\nEXCLUDING 706.5 nm")
print(f"Intercept A = {A_no:.6f}")
print(f"Gradient B = {B_no:.6f} micrometres^2")
print(f"R-squared = {fit_no_anomaly[4]:.6f}")
print(f"Chi-squared = {fit_no_anomaly[5]:.4f}")
print(f"Reduced chi-squared = {fit_no_anomaly[6]:.4f}")


#GRAPH 1: REFRACTIVE INDEX AGAINST WAVELENGTH

fig, ax = plt.subplots(figsize=(8, 6))

ax.errorbar(
    wavelengths,
    refractive_index,
    yerr=uncertainty_n,
    fmt="o",
    color=STEEL_BLUE,
    ecolor=GREY,
    capsize=4,
    markersize=6,
    label="Experimental measurements"
)

# Cauchy fit using all seven wavelengths
# Evaluate the fitted Cauchy equation against wavelength

wavelength_line_nm = np.linspace(
    np.min(wavelengths),
    np.max(wavelengths),
    300
)

wavelength_line_um = wavelength_line_nm / 1000

n_line_all = (
    A_all + B_all / wavelength_line_um**2
)

n_line_no = (
    A_no + B_no / wavelength_line_um**2
)

ax.plot(
    wavelength_line_nm,
    n_line_all,
    color=PALE_BLUE,
    linewidth=2.5,
    label="Cauchy fit: all wavelengths"
)

# Cauchy fit excluding 706.5 nm

ax.plot(
    wavelength_line_nm,
    n_line_no,
    color=PALE_PINK,
    linewidth=2.5,
    linestyle="--",
    label="Cauchy fit: excluding 706.5 nm"
)

#Highlight the anomalous wavelength measurement

anomaly_index = np.where(
    wavelengths == anomalous_wavelength
)[0][0]

ax.scatter(
    wavelengths[anomaly_index],
    refractive_index[anomaly_index],
    s=100,
    facecolors="none",
    edgecolors=PURPLE,
    linewidths=2,
    label="706.5 nm measurement"
)

ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Refractive index, n")
ax.set_title("Refractive Index Against Wavelength")

ax.grid(True)
ax.legend()
style_axes(ax)

plt.tight_layout()
plt.show()

#GRAPH 2: CAUCHY LINEARISATION

fig, ax = plt.subplots(figsize=(9, 7))

# Experimental measurements
ax.errorbar(
    x,
    y,
    yerr=sigma,
    fmt="o",
    color=BLACK,
    ecolor=GREY,
    capsize=4,
    markersize=6,
    label="Experimental measurements"
)

# Weighted fit including all seven wavelengths
ax.plot(
    x_line,
    y_line_all,
    color=PALE_BLUE,
    linewidth=2.5,
    label=(
        f"All wavelengths: "
        f"n = {A_all:.4f} + {B_all:.5f}x"
    )
)

# Weighted fit excluding anomalous 706.5 nm
ax.plot(
    x_line,
    y_line_no,
    color=DARK_PINK,
    linewidth=2.5,
    linestyle="--",
    label=(
        f"Excluding 706.5 nm: "
        f"n = {A_no:.4f} + {B_no:.5f}x"
    )
)

# Highlight the 706.5 nm point
anomaly_index = np.where(
    wavelengths == anomalous_wavelength
)[0][0]

ax.scatter(
    x[anomaly_index],
    y[anomaly_index],
    s=100,
    facecolors="none",
    edgecolors=PURPLE,
    linewidths=2,
    label="706.5 nm measurement"
)

ax.set_xlabel(
    r"$1/\lambda^2$ ($\mu$m$^{-2}$)"
)

ax.set_ylabel("Refractive index, n")

ax.set_title(
    "Cauchy Linearisation: Weighted Fits"
)

ax.grid(True)
ax.legend()
style_axes(ax)

plt.tight_layout()
plt.show()


#RESIDUAL GRAPHS: ALL WAVELENGTHS AND WITHOUT ANOMALY

residuals_all = fit_all[3]
residuals_no = fit_no_anomaly[3]

# Calculate common axis limits for both graphs
residual_limit = 1.05 * max(
    np.max(np.abs(residuals_all) + uncertainty_n),
    np.max(
        np.abs(residuals_no) +
        sigma[mask_without_anomaly]
    )
)

x_min = np.min(wavelengths)
x_max = np.max(wavelengths)

# Set identical axis increments
x_step = 50
y_step = 0.01

# Store the data and settings for both graphs
residual_graphs = [
    {
        "x": wavelengths,
        "residuals": residuals_all,
        "uncertainty": uncertainty_n,
        "colour": STEEL_BLUE,
        "title": "Cauchy Fit Residuals: All Wavelengths"
    },
    {
        "x": wavelengths[mask_without_anomaly],
        "residuals": residuals_no,
        "uncertainty": sigma[mask_without_anomaly],
        "colour": DARK_PINK,
        "title": "Cauchy Fit Residuals: Excluding 706.5 nm"
    }
]

# Produce both residual graphs
for graph in residual_graphs:

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.axhline(
        0,
        color=BLACK,
        linewidth=1
    )

    ax.errorbar(
        graph["x"],
        graph["residuals"],
        yerr=graph["uncertainty"],
        fmt="o",
        color=graph["colour"],
        ecolor=GREY,
        capsize=4,
        markersize=6
    )

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Residual in refractive index")
    ax.set_title(graph["title"])

    # Identical axis limits
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.02, 0.05)

    # Identical axis increments
    ax.set_xticks(np.arange(
        np.floor(x_min / x_step) * x_step,
        x_max + x_step,
        x_step
    ))

    ax.set_yticks(np.arange(
        -0.02,
        0.05,
        y_step
    ))

    ax.grid(
        True,
        which="major",
        color="#D3D3D3",
        linewidth=0.7,
        alpha=0.7
    )

    style_axes(ax)

    plt.tight_layout()
    plt.show()
    # Prism-Spectroscopy-Data-Analysis.
