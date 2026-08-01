
# README — Trajectory-Based Climate Reconstruction Schematic

## Overview

This document describes the design of a **publication-style scientific schematic** illustrating a **trajectory-based climate reconstruction framework** that assimilates **proxy observations across time**.

The figure is intended for use in a **climate reconstruction or data assimilation methods paper**. It visually explains how proxy observations are incorporated into a dynamical framework to estimate the full climate trajectory.

The schematic should resemble a **refined version of a hand-drawn conceptual sketch**, using:

* clear boxes
* directional arrows
* simple mathematical notation
* minimal visual clutter

The goal is a **clean, intuitive conceptual diagram** suitable for academic publication.

---

# Overall Layout

The figure uses a **left-to-right layout** with **three conceptual layers**:

```
Top Layer:      Timeline + Proxy Observations
Middle Layer:   Climate Model Dynamics
Bottom Layer:   Cost Function + Optimization
```

The three layers should align vertically and share a consistent **time direction from left to right**.

Use **vector graphics** with a **white background**.

---

# Top Layer — Timeline and Proxy Observations

### Timeline

Draw a **horizontal timeline** representing the reconstruction period.

Example labels:

```
t₀ = 500 BCE ------------------------------ t_now = 2000 CE
```

Above the timeline include the model timestep:

```
Δt = 3 months
```

Add a thin arrow showing **time progressing forward**.

---

### Proxy Observations

Mark several proxy observation locations along the timeline.

Example proxy types:

* pollen
* tree rings
* boreholes

Use either:

* small proxy icons, or
* simple text labels

Proxy observations should be shown at **irregular positions along the timeline**.

This visually communicates that:

* proxy data are **not evenly spaced in time**
* different proxies may represent **different temporal resolutions**: tree rings (annual), pollen (100s of years), boreholes (multi-century)
* boreholes: represent **integrated temperature over long periods**, from 1300 to 2000, while tree rings and pollen represent more **instantaneous snapshots**.

---

# Middle Layer — Climate Model Dynamics

Below the timeline, draw a **model trajectory evolving through time**.

This can be represented as a smooth line or arrow moving from **t₀ → t_now**.

Label the state evolution equation:

[
x_t = G x_{t-1} + n_t
]

Where:

* (x_t) = vector, climate state vector
* (G) = matrix, climate model or emulator dynamics
* (n_t) = vector, model error increments

This layer represents the **continuous climate trajectory produced by the model**.

The model trajectory should visually connect to the proxy observations above, indicating that the trajectory is constrained by the data.

---

# Bottom Layer — Cost Function and Optimization

### Control Variables

On the left side of the bottom layer, show the **control variable vector**:

[
\begin{bmatrix}
x_0 \
n_1 \
n_2 \
\vdots \
n_{now}
\end{bmatrix}
]

This vector contains:

* the **initial state**, vector (x_0)
* the **model-error increments through time**, vectors (n_1, n_2, ..., n_{now})

An arrow should point from this vector toward the cost function.

---

### Cost Function

Display the cost function:

[
J =
x_0^T B^{-1} x_0
+
\sum_{t=1}^{t_{now}} n_t^T Q^{-1} n_t
+
\sum_{}^{all proxies} (y - H(x))^2
]

The three terms represent:

| Term                | Meaning                                    |
| ------------------- | ------------------------------------------ |
| (x_0^T B^{-1} x_0)  | background constraint on the initial state |
| (\sum n_t^T Q^{-1} n_t)  | penalty on model-error increments          |
| (\sum (y - H(x))^2) | proxy observation misfit                   |

Small labels can be added near each term to indicate their interpretation.

---

### Optimization Step

Add an arrow labeled:

```
optimization
```

pointing to the **optimized control vector**:

[
\begin{bmatrix}
x_0 \
n_1 \
\vdots \
n_{now}
\end{bmatrix}
]

This illustrates that the algorithm **adjusts the initial state and model-error increments to best match the proxy observations**.

---

# Visual Style Guidelines

The schematic should resemble a **clean version of the original hand-drawn concept**.

Recommended style:

* thin black lines
* simple arrows
* minimal text
* uncluttered layout
* vector graphics

Optional subtle color scheme:

| Element            | Color  |
| ------------------ | ------ |
| model dynamics     | blue   |
| proxy observations | green  |
| cost function      | red    |
| optimization       | purple |

Avoid:

* heavy shading
* 3D effects
* unnecessary graphical decoration

The emphasis should be on **clarity and conceptual explanation**.

---

# Intended Use

This schematic is designed to appear in:

* climate reconstruction papers
* data assimilation method descriptions
* conceptual framework figures
* overview diagrams of trajectory-based assimilation systems

The figure should clearly communicate that:

**the full climate trajectory is optimized jointly by combining model dynamics with proxy observations across time.**
