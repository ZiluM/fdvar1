import torch

def compute_annual_mean_for_combo(
    x: torch.Tensor,
    time: torch.Tensor,
    month_combo: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the annual mean for a SINGLE month combination from a
    seasonal-resolution time series using a matrix-vector product.
    (Corrected version)
    """
    # --- 1. Input Validation (unchanged) ---
    if not all(isinstance(arg, torch.Tensor) for arg in [x, time]):
        raise TypeError("Inputs 'x' and 'time' must be torch.Tensor.")
    if x.dim() != 1 or time.dim() != 1:
        raise ValueError("Input tensors 'x' and 'time' must be 1D.")
    if len(x) != len(time):
        raise ValueError("Input tensors 'x' and 'time' must have the same length.")
    if len(x) < 8:
        raise ValueError("Input tensor 'x' must have at least 8 values (2 years of seasons).")
    if len(x) % 4 != 0:
        raise ValueError("Length of input 'x' must be a multiple of 4 (for 4 seasons).")

    # === FIX: Create a comprehensive and correct mapping ===
    # This maps each month in a combo to its (year_offset, season_index)
    month_to_season_map = {
        # Months for current year's seasons
        -12: (0, 0), 1: (0, 0), 2: (0, 0),  # DJF(current)
          3: (0, 1), 4: (0, 1), 5: (0, 1),  # MAM(current)
          6: (0, 2), 7: (0, 2), 8: (0, 2),  # JJA(current)
          9: (0, 3), 10:(0, 3), 11:(0, 3), # SON(current)
        # Months for previous year's seasons
         -1: (-1, 3),  -2: (-1, 3),  -3: (-1, 3), # SON(previous) - using -1,-2,-3 for generality
         -4: (-1, 2),  -5: (-1, 2),  -6: (-1, 2), # JJA(previous)
         -7: (-1, 1),  -8: (-1, 1),  -9: (-1, 1), # MAM(previous)
        -10: (-1, 0), -11: (-1, 0),             # DJF(previous)
    }
    # Remap combo months based on prompt (e.g., -9,-10,-11 are MAM, not SON)
    # The prompt's combos imply a slightly different negative month convention
    month_to_season_map[-9] = (-1, 3); month_to_season_map[-10] = (-1, 3); month_to_season_map[-11] = (-1, 3) # SON prev
    month_to_season_map[-6] = (-1, 2); month_to_season_map[-7] = (-1, 2); month_to_season_map[-8] = (-1, 2) # JJA prev
    # etc... the first map is more standard, but we adjust for the provided combos

    all_years = torch.floor(time[::4]).long()
    target_years = all_years[1:]

    # --- 3. Build the Weight Vector (w) ---
    w = torch.zeros(8, dtype=x.dtype, device=x.device)

    required_seasons = set()
    for month in month_combo:
        if month not in month_to_season_map:
             raise ValueError(f"Invalid month '{month}' in combo. Not in [-12, 11] or mapping is incomplete.")
        # Use the new map to get the correct (offset, season) tuple
        required_seasons.add(month_to_season_map[month])

    num_seasons_in_avg = len(required_seasons)
    if num_seasons_in_avg > 0:
        weight = 1.0 / num_seasons_in_avg
        for year_offset, season_idx in required_seasons:
            window_idx = (year_offset + 1) * 4 + season_idx
            w[window_idx] = weight

    # --- 4. & 5. Computation (unchanged) ---
    X_transformed = x.unfold(dimension=0, size=8, step=4)
    y = X_transformed @ w

    return target_years, y




def compute_annual_mean_for_combo(
    x: torch.Tensor,
    time: torch.Tensor,
    month_combo: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    "Smart" function that computes means for all years, including the first.
    It pads the beginning by REPEATING the first year's seasonal values.
    This avoids NaNs but introduces an assumption about the missing data.
    """
    # --- Input Validation (unchanged) ---
    if not all(isinstance(arg, torch.Tensor) for arg in [x, time]):
        raise TypeError("Inputs 'x' and 'time' must be torch.Tensor.")
    if x.dim() != 1 or time.dim() != 1:
        raise ValueError("Input tensors 'x' and 'time' must be 1D.")
    if len(x) != len(time):
        raise ValueError("Input tensors 'x' and 'time' must have the same length.")
    if len(x) % 4 != 0:
        raise ValueError("Length of input 'x' must be a multiple of 4 (for 4 seasons).")
    if len(x) < 4:
         raise ValueError("Input 'x' must have at least one full year of data.")

    # --- Core modification: Padding Strategy ---
    all_years = torch.floor(time[::4]).long()
    target_years = all_years
    # Instead of NaN, use the first 4 elements of x as padding.
    padding = x[:4] 
    x_padded = torch.cat([padding, x])

    # The rest of the function is identical to the "smart" NaN version
    X_transformed = x_padded.unfold(dimension=0, size=8, step=4)
    
    month_to_season_map = {
        -12: (0, 0), 1: (0, 0), 2: (0, 0),
          3: (0, 1), 4: (0, 1), 5: (0, 1),
          6: (0, 2), 7: (0, 2), 8: (0, 2),
          9: (0, 3), 10:(0, 3), 11:(0, 3),
         -9: (-1, 3), -10: (-1, 3), -11: (-1, 3),
         -6: (-1, 2), -7: (-1, 2),  -8: (-1, 2),
    }
    w = torch.zeros(8, dtype=x.dtype, device=x.device)
    required_seasons = set()
    for month in month_combo:
        required_seasons.add(month_to_season_map[month])
    num_seasons_in_avg = len(required_seasons)
    if num_seasons_in_avg > 0:
        weight = 1.0 / num_seasons_in_avg
        for year_offset, season_idx in required_seasons:
            window_idx = (year_offset + 1) * 4 + season_idx
            w[window_idx] = weight

    y = X_transformed @ w

    return target_years, y




def compute_annual_mean_for_combo_2d(
    x: torch.Tensor,
    time: torch.Tensor,
    month_combo: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes annual means for a single month combination from a seasonal time series.
    This function handles both 1D (time,) and 2D (time, num) input tensors for x.
    It pads the beginning by REPEATING the first year's seasonal values.
    """
    # --- 1. Input Validation ---
    if not all(isinstance(arg, torch.Tensor) for arg in [x, time]):
        raise TypeError("Inputs 'x' and 'time' must be torch.Tensor.")
    if x.dim() not in [1, 2]:
        raise ValueError("Input tensor 'x' must be 1D or 2D.")
    if time.dim() != 1:
        raise ValueError("Input tensor 'time' must be 1D.")
    if x.shape[0] != len(time):
        raise ValueError("The time dimension of 'x' must have the same length as 'time'.")
    if x.shape[0] % 4 != 0:
        raise ValueError("The time dimension of 'x' must be a multiple of 4.")
    if x.shape[0] < 4:
         raise ValueError("Input 'x' must have at least one full year of data.")

    # --- Handle 1D input by temporarily making it 2D for consistent logic ---
    is_1d_input = (x.dim() == 1)
    if is_1d_input:
        x = x.unsqueeze(1) # Shape becomes (time, 1)

    # --- 2. Setup and Padding Strategy ---
    all_years = torch.floor(time[::4]).long()
    target_years = all_years
    
    # Pad by repeating the first year's data across all `num` columns
    padding = x[:4, :] 
    x_padded = torch.cat([padding, x], dim=0)

    # --- 3. Build Weight Vector (w) ---
    # This part is identical, as the temporal weights are the same for all columns.
    month_to_season_map = {
        -12: (0, 0), 1: (0, 0), 2: (0, 0),
          3: (0, 1), 4: (0, 1), 5: (0, 1),
          6: (0, 2), 7: (0, 2), 8: (0, 2),
          9: (0, 3), 10:(0, 3), 11:(0, 3),
         -9: (-1, 3), -10: (-1, 3), -11: (-1, 3),
         -6: (-1, 2), -7: (-1, 2),  -8: (-1, 2),
    }
    w = torch.zeros(8, dtype=x.dtype, device=x.device)
    required_seasons = set()
    for month in month_combo:
        required_seasons.add(month_to_season_map[month])
    num_seasons_in_avg = len(required_seasons)
    if num_seasons_in_avg > 0:
        weight = 1.0 / num_seasons_in_avg
        for year_offset, season_idx in required_seasons:
            window_idx = (year_offset + 1) * 4 + season_idx
            w[window_idx] = weight

    # --- 4. Unfold and Batched Matrix Multiplication ---
    # `unfold` on dim 0 of a (time, num) tensor creates a (n_years, num, 8) tensor.
    # Each "slice" along the `num` dimension is an (n_years, 8) matrix.
    X_unfolded = x_padded.unfold(dimension=0, size=8, step=4)
    
    # This is a batched matrix-vector multiplication.
    # PyTorch broadcasts `w` to apply to the last dimension of X_unfolded.
    # Shape: (n_years, num, 8) @ (8,) -> (n_years, num)
    y = X_unfolded @ w

    # --- 5. Finalize Output Shape ---
    # If the original input was 1D, squeeze the result back to 1D.
    if is_1d_input:
        y = y.squeeze(1)

    return target_years, y

# --- Base Data ---
x_1d = torch.arange(20, dtype=torch.float32)
time = torch.tensor([y + (m - 1)/12 for y in range(1900, 1905) for m in [1.5, 4.5, 7.5, 10.5]])
combo = [-9, -10, -11, -12, 1, 2] # SON(prev) + DJF(curr)

print("--- Test Case 1: 1D Input (Backward Compatibility) ---")
years, y_1d_output = compute_annual_mean_for_combo_2d(x_1d, time, combo)

print(f"Input shape: {x_1d.shape}")
print(f"Output shape: {y_1d_output.shape}")
print(f"Output years: {years.numpy()}")
print(f"Output means: {y_1d_output.numpy()}")
# Expected for 1900: mean(SON(1900_imputed), DJF(1900)) = mean(3.0, 0.0) = 1.5
print(f"Check for 1900: Expected=1.5, Calculated={y_1d_output[0]:.1f}")

# Create a 2D input tensor with 2 "num" columns
x_2d_col1 = torch.arange(20, dtype=torch.float32).unsqueeze(1)
x_2d_col2 = torch.arange(20, dtype=torch.float32).unsqueeze(1) * 10
x_2d = torch.cat([x_2d_col1, x_2d_col2], dim=1)

print("\n--- Test Case 2: 2D Input ---")
years, y_2d_output = compute_annual_mean_for_combo_2d(x_2d, time, combo)

print(f"Input shape: {x_2d.shape}")
# print("Input data:\n", x_2d)
print(f"Output shape: {y_2d_output.shape}")
print(f"Output years: {years.numpy()}")
print("Output means:\n", y_2d_output)

# Verification
# The output for the first column should be the same as the 1D test case
col1_matches = torch.allclose(y_2d_output[:, 0], y_1d_output)
# The output for the second column should be 10x the first
col2_is_10x_col1 = torch.allclose(y_2d_output[:, 1], y_2d_output[:, 0] * 10)

print(f"\nVerification:")
print(f"  - Output for Column 1 matches 1D case: {col1_matches}")
print(f"  - Output for Column 2 is 10x Column 1: {col2_is_10x_col1}")


print("\n--- Test Case 1: Heterogeneous Columns ---")
col1 = torch.arange(20, dtype=torch.float32).unsqueeze(1)  # [0, 1, 2...]
col2 = torch.ones(20, 1) * 100                             # [100, 100, 100...]
col3 = -torch.arange(20, dtype=torch.float32).unsqueeze(1) # [0, -1, -2...]
x_hetero = torch.cat([col1, col2, col3], dim=1)

combo = [-12, 1, 2, 3, 4, 5] # DJF(curr) + MAM(curr)

years, y = compute_annual_mean_for_combo_2d(x_hetero, time, combo)
print(f"Input shape: {x_hetero.shape}")
print(f"Output shape: {y.shape}")
print("Output means:\n", y)

# Verification for the year 1902 (index 2)
# Col 1: Needs DJF(1902) and MAM(1902). Values are 8 and 9. Mean = 8.5
# Col 2: Needs DJF(1902) and MAM(1902). Values are 100 and 100. Mean = 100.0
# Col 3: Needs DJF(1902) and MAM(1902). Values are -8 and -9. Mean = -8.5
expected_1902 = torch.tensor([8.5, 100.0, -8.5])
print(f"\nVerification for 1902:")
print(f"  Expected: {expected_1902.numpy()}")
print(f"Calculated: {y[2].numpy()}")
assert torch.allclose(y[2], expected_1902)