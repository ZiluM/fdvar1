import torch
import numpy as np
import time as tm
import matplotlib.pyplot as plt
from obs_operator import average_to_observation_times

def test_basic_functionality():
    """Test basic functionality with simple cases."""
    print("Testing basic functionality...")
    
    # Test 1D case
    x_1d = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    time = torch.tensor([1950.0, 1951.0, 1952.0, 1953.0, 1954.0, 1955.0, 1956.0, 1957.0])
    y_time = torch.tensor([1951.0, 1955.0])  # Exact matches
    dt = 1.0
    
    avg_vals, valid_times = average_to_observation_times(x_1d, time, y_time, dt)
    print(f"1D test - Expected: [2.0, 6.0], Got: {avg_vals}")
    assert torch.allclose(avg_vals, torch.tensor([2.0, 6.0])), "1D exact match failed"
    
    # Test 2D case
    x_2d = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    time_2d = torch.tensor([1950.0, 1951.0, 1952.0, 1953.0])
    y_time_2d = torch.tensor([1951.5])  # Between 1951 and 1952
    dt_2d = 2.0  # Window covers 1950.5 to 1952.5
    
    avg_vals_2d, valid_times_2d = average_to_observation_times(x_2d, time_2d, y_time_2d, dt_2d)
    expected_2d = torch.tensor([[2.5, 25.0]])  # Average of [2,20] and [3,30]
    print(f"2D test - Expected: {expected_2d}, Got: {avg_vals_2d}")
    assert torch.allclose(avg_vals_2d, expected_2d), "2D averaging failed"
    
    print("✓ Basic functionality tests passed\n")

def test_edge_cases():
    """Test edge cases and error handling."""
    print("Testing edge cases...")
    
    # Test with no overlapping times
    x = torch.tensor([1.0, 2.0, 3.0])
    time = torch.tensor([1950.0, 1951.0, 1952.0])
    y_time = torch.tensor([1960.0])  # No overlap
    dt = 1.0
    
    avg_vals, valid_times = average_to_observation_times(x, time, y_time, dt)
    assert len(avg_vals) == 0, "Should return empty for no overlap"
    assert len(valid_times) == 0, "Should return empty times for no overlap"
    print(avg_vals, valid_times)
    print("✓ No overlap case handled correctly")
    
    # Test with partial overlap
    y_time_partial = torch.tensor([1949.5, 1951.0, 1970.0])
    dt_partial = 1.0
    avg_vals_partial, valid_times_partial = average_to_observation_times(x, time, y_time_partial, dt_partial)
    assert len(avg_vals_partial) == 2, f"Expected 2 valid observations, got {len(avg_vals_partial)}"
    print("✓ Partial overlap case handled correctly")
    
    # Test window averaging
    x_window = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    time_window = torch.tensor([1950.0, 1951.0, 1952.0, 1953.0, 1954.0])
    y_time_window = torch.tensor([1952.0])  # Center point
    dt_window = 3.0  # Window covers 1950.5 to 1953.5, should include 1951, 1952, 1953

    avg_vals_window, valid_times_window = average_to_observation_times(x_window, time_window, y_time_window, dt_window)
    expected_window = torch.tensor([3.0])  # Average of [2, 3, 4]
    expected_values = torch.tensor([3.0])
    print(f"Window averaging - Expected: {expected_window}, Got: {avg_vals_window}")
    assert torch.allclose(avg_vals_window, expected_window), "Window averaging failed"
    
    print("✓ Edge cases tests passed\n")

def test_extreme_cases():
    """Test extreme cases with large windows, sparse observations, and edge conditions."""
    print("Testing extreme cases...")
    
    # Case 1: Very large window size (dt=30) with sparse observations
    x_large = torch.randn(200)  # 200 time points from 1800-1999
    time_large = torch.linspace(1800, 1999, 200)
    y_time_sparse = torch.tensor([1850.5, 1920.1, 1922.5, 1980.7])  # Sparse irregular observations
    dt_large = 30.0  # Very large window
    
    avg_vals_large, valid_times_large = average_to_observation_times(x_large, time_large, y_time_sparse, dt_large)
    print(f"Large window test - Input shape: {x_large.shape}, Output shape: {avg_vals_large.shape}")
    print(f"Valid observation times: {valid_times_large}")
    assert len(avg_vals_large) == len(y_time_sparse), "All observations should be valid with large window"
    
    # Case 2: Medium window with irregular spacing
    x_med = torch.arange(1.0, 101.0)  # Values 1 to 100
    time_med = torch.linspace(1900, 1999, 100)  # Regular 1-year spacing
    y_time_irreg = torch.tensor([1910.3, 1915.7, 1920.1, 1925.9, 1930.2, 1935.8])  # Irregular spacing
    dt_med = 15.0  # Medium window
    
    avg_vals_med, valid_times_med = average_to_observation_times(x_med, time_med, y_time_irreg, dt_med)
    print(f"Medium window irregular spacing - Valid obs: {len(valid_times_med)}/{len(y_time_irreg)}")
    
    # Case 3: Small window with dense observations (some may not have data)
    x_dense = torch.sin(torch.linspace(0, 4*np.pi, 50))  # Sinusoidal data
    time_dense = torch.linspace(1950, 1999, 50)  # 1-year spacing
    y_time_very_dense = torch.tensor([1949.8, 1950.2, 1951.1, 1951.3, 1951.7, 1999.1, 1999.9])  # Very dense + edge cases
    dt_small = 1.5  # Small window
    
    avg_vals_dense, valid_times_dense = average_to_observation_times(x_dense, time_dense, y_time_very_dense, dt_small)
    print(f"Small window dense obs - Valid obs: {len(valid_times_dense)}/{len(y_time_very_dense)}")
    
    # Case 4: Window exactly at data boundaries
    x_boundary = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
    time_boundary = torch.tensor([2000.0, 2001.0, 2002.0, 2003.0, 2004.0])
    y_time_boundary = torch.tensor([1999.5, 2000.0, 2004.0, 2004.5])  # At exact boundaries
    dt_boundary = 1.0
    
    avg_vals_boundary, valid_times_boundary = average_to_observation_times(x_boundary, time_boundary, y_time_boundary, dt_boundary)
    print(f"Boundary test - Valid obs: {len(valid_times_boundary)}/{len(y_time_boundary)}")
    print(f"Boundary values: {avg_vals_boundary}, times: {valid_times_boundary}")
    
    # Case 5: 2D data with extreme window size
    x_2d_extreme = torch.randn(150, 20)  # 150 time points, 20 dimensions
    time_2d_extreme = torch.linspace(1850, 1999, 150)
    y_time_2d_extreme = torch.tensor([1860.3, 1890.7, 1920.1, 1950.5, 1980.9])
    dt_2d_extreme = 25.0  # Large window covering ~50 years
    
    avg_vals_2d_extreme, valid_times_2d_extreme = average_to_observation_times(x_2d_extreme, time_2d_extreme, y_time_2d_extreme, dt_2d_extreme)
    print(f"2D extreme window - Input: {x_2d_extreme.shape}, Output: {avg_vals_2d_extreme.shape}")
    
    # Case 6: Window larger than entire data range
    x_huge_window = torch.tensor([1.0, 2.0, 3.0])
    time_huge_window = torch.tensor([1990.0, 1991.0, 1992.0])
    y_time_huge_window = torch.tensor([1991.0])
    dt_huge = 100.0  # Window much larger than data range
    
    avg_vals_huge, valid_times_huge = average_to_observation_times(x_huge_window, time_huge_window, y_time_huge_window, dt_huge)
    expected_avg = torch.tensor([2.0])  # Should average all three values
    print(f"Huge window test - Expected: {expected_avg}, Got: {avg_vals_huge}")
    assert torch.allclose(avg_vals_huge, expected_avg), "Huge window should average all data"
    
    # Case 7: Multiple observations with overlapping large windows
    x_overlap = torch.arange(1.0, 21.0)  # 1 to 20
    time_overlap = torch.linspace(1980, 1999, 20)
    y_time_overlap = torch.tensor([1985.0, 1987.0, 1989.0])  # Close observations
    dt_overlap = 8.0  # Large overlapping windows
    
    avg_vals_overlap, valid_times_overlap = average_to_observation_times(x_overlap, time_overlap, y_time_overlap, dt_overlap)
    print(f"Overlapping windows - All valid: {len(valid_times_overlap) == 3}")
    
    # Case 8: Single observation with various window sizes
    x_single = torch.tensor([5.0, 10.0, 15.0, 20.0, 25.0])
    time_single = torch.tensor([2010.0, 2011.0, 2012.0, 2013.0, 2014.0])
    y_time_single = torch.tensor([2012.0])  # Single observation in center
    
    for dt_test in [1.0, 3.0, 10.0, 20.0]:
        avg_single, _ = average_to_observation_times(x_single, time_single, y_time_single, dt_test)
        print(f"Single obs, dt={dt_test}: avg={avg_single.item():.2f}")
    
    print("✓ Extreme cases tests passed\n")

def test_performance_comparison():
    """Compare performance of vectorized vs loop-based implementation."""
    print("Testing performance...")
    
    # Create larger test data
    n_time = 1000
    n_obs = 100
    n_dim = 50
    
    x = torch.randn(n_time, n_dim)
    time = torch.linspace(1850, 2000, n_time)
    y_time = torch.linspace(1860, 1990, n_obs)
    dt = 5.0
    
    # Time the vectorized implementation
    start_time = tm.time()
    for _ in range(10):  # Run multiple times for better timing
        avg_vals, valid_times = average_to_observation_times(x, time, y_time, dt)
    vectorized_time = (tm.time() - start_time) / 10

    print(f"Vectorized implementation: {vectorized_time:.4f} seconds")
    print(f"Data shape: x{x.shape}, y_time{y_time.shape}")
    print(f"Output shape: {avg_vals.shape}")
    print("✓ Performance test completed\n")

def test_loop_based_implementation(x, time, y_time, dt):
    """Reference implementation using loops for comparison."""
    device = x.device
    dtype = x.dtype
    
    is_1d_input = (x.dim() == 1)
    if is_1d_input:
        x = x.unsqueeze(1)
    
    n_obs = y_time.shape[0]
    n_dim = x.shape[1]
    
    averaged_values = torch.zeros(n_obs, n_dim, device=device, dtype=dtype)
    valid_mask = torch.zeros(n_obs, device=device, dtype=torch.bool)
    
    half_window = dt / 2.0
    
    for i, obs_time in enumerate(y_time):
        window_start = obs_time - half_window
        window_end = obs_time + half_window
        in_window = (time >= window_start) & (time <= window_end)
        
        if torch.any(in_window):
            window_values = x[in_window]
            averaged_values[i] = torch.mean(window_values, dim=0)
            valid_mask[i] = True
    
    averaged_values = averaged_values[valid_mask]
    valid_obs_times = y_time[valid_mask]
    
    if is_1d_input:
        averaged_values = averaged_values.squeeze(1)
    
    return averaged_values, valid_obs_times

def test_correctness_vs_reference():
    """Test vectorized implementation against reference loop implementation."""
    print("Testing correctness against reference implementation...")
    
    # Test with various scenarios
    test_cases = [
        # Case 1: Simple 1D
        {
            'x': torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]),
            'time': torch.tensor([1950.0, 1951.0, 1952.0, 1953.0, 1954.0]),
            'y_time': torch.tensor([1951.0, 1953.0]),
            'dt': 1.0
        },
        # Case 2: 2D with overlapping windows
        {
            'x': torch.randn(20, 3),
            'time': torch.linspace(1900, 1919, 20),
            'y_time': torch.tensor([1905.5, 1910.0, 1915.2]),
            'dt': 3.0
        },
        # Case 3: Large window
        {
            'x': torch.randn(100, 5),
            'time': torch.linspace(1800, 1899, 100),
            'y_time': torch.linspace(1820, 1880, 15),
            'dt': 10.0
        }
    ]
    
    for i, case in enumerate(test_cases):
        print(f"Testing case {i+1}...")
        
        # Vectorized implementation
        vec_avg, vec_times = average_to_observation_times(
            case['x'], case['time'], case['y_time'], case['dt']
        )
        
        # Reference loop implementation
        ref_avg, ref_times = test_loop_based_implementation(
            case['x'], case['time'], case['y_time'], case['dt']
        )
        
        # Compare results
        assert torch.allclose(vec_avg, ref_avg, atol=1e-6), f"Case {i+1}: Averaged values don't match"
        assert torch.equal(vec_times, ref_times), f"Case {i+1}: Valid times don't match"
        print(f"✓ Case {i+1} passed")
    
    print("✓ All correctness tests passed\n")

def test_gpu_compatibility():
    """Test GPU compatibility if CUDA is available."""
    if torch.cuda.is_available():
        print("Testing GPU compatibility...")
        
        x = torch.randn(100, 10).cuda()
        time = torch.linspace(1900, 1999, 100).cuda()
        y_time = torch.linspace(1920, 1980, 20).cuda()
        dt = 5.0
        
        avg_vals, valid_times = average_to_observation_times(x, time, y_time, dt)
        
        assert avg_vals.device.type == 'cuda', "Output should be on GPU"
        assert valid_times.device.type == 'cuda', "Valid times should be on GPU"
        
        print("✓ GPU compatibility test passed\n")
    else:
        print("CUDA not available, skipping GPU test\n")

def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("TESTING AVERAGE_TO_OBSERVATION_TIMES FUNCTION")
    print("=" * 60)
    
    test_basic_functionality()
    test_edge_cases()
    test_extreme_cases()
    test_challenging_scenarios()
    test_extreme_window_combinations()
    test_correctness_vs_reference()
    test_performance_comparison()
    test_numpy_version()
    compare_pytorch_numpy_versions()
    test_gpu_compatibility()
    
    print("=" * 60)
    print("ALL TESTS PASSED! ✓")
    print("=" * 60)

def test_numpy_version():
    """Test the NumPy version of the function."""
    print("Testing NumPy version...")
    
    # Import the numpy version
    try:
        from obs_operator import average_to_observation_times_numpy
    except ImportError:
        print("NumPy version not found, skipping...")
        return
    
    # Test 1D case
    x_1d = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    time = np.array([1950.0, 1951.0, 1952.0, 1953.0, 1954.0, 1955.0, 1956.0, 1957.0])
    y_time = np.array([1951.0, 1955.0])  # Exact matches
    dt = 1.0
    
    avg_vals, valid_times = average_to_observation_times_numpy(x_1d, time, y_time, dt)
    print(f"NumPy 1D test - Expected: [2.0, 6.0], Got: {avg_vals}")
    assert np.allclose(avg_vals, np.array([2.0, 6.0])), "NumPy 1D exact match failed"
    
    # Test 2D case
    x_2d = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    time_2d = np.array([1950.0, 1951.0, 1952.0, 1953.0])
    y_time_2d = np.array([1951.5])  # Between 1951 and 1952
    dt_2d = 2.0  # Window covers 1950.5 to 1952.5
    
    avg_vals_2d, valid_times_2d = average_to_observation_times_numpy(x_2d, time_2d, y_time_2d, dt_2d)
    expected_2d = np.array([[2.5, 25.0]])  # Average of [2,20] and [3,30]
    print(f"NumPy 2D test - Expected: {expected_2d}, Got: {avg_vals_2d}")
    assert np.allclose(avg_vals_2d, expected_2d), "NumPy 2D averaging failed"
    
    print("✓ NumPy version tests passed\n")

def compare_pytorch_numpy_versions():
    """Compare PyTorch and NumPy versions for consistency."""
    print("Comparing PyTorch vs NumPy versions...")
    
    try:
        from obs_operator import average_to_observation_times_numpy
    except ImportError:
        print("NumPy version not found, skipping comparison...")
        return
    
    # Test data
    x_np = np.random.randn(50, 3)
    time_np = np.linspace(1900, 1949, 50)
    y_time_np = np.array([1910.5, 1925.3, 1940.1])
    dt = 5.0
    
    # Convert to PyTorch
    x_torch = torch.from_numpy(x_np.copy()).float()
    time_torch = torch.from_numpy(time_np.copy()).float()
    y_time_torch = torch.from_numpy(y_time_np.copy()).float()
    
    # Run both versions
    avg_np, times_np = average_to_observation_times_numpy(x_np, time_np, y_time_np, dt)
    avg_torch, times_torch = average_to_observation_times(x_torch, time_torch, y_time_torch, dt)
    
    # Compare results
    assert np.allclose(avg_np, avg_torch.numpy(), atol=1e-6), "PyTorch vs NumPy values don't match"
    assert np.allclose(times_np, times_torch.numpy(), atol=1e-6), "PyTorch vs NumPy times don't match"
    
    print("✓ PyTorch and NumPy versions produce identical results\n")

def test_challenging_scenarios():
    """Test very challenging scenarios with specific combinations like y_time=[1920.1, 1922.5] and various dt values."""
    print("Testing challenging scenarios...")
    
    # Common setup: Historical climate data from 1900-1950 with irregular observations
    x_historical = torch.sin(torch.linspace(0, 10*np.pi, 200)) + 0.1 * torch.randn(200)  # Noisy sinusoidal climate data
    time_historical = torch.linspace(1900, 1949.75, 200)  # 200 points over 50 years (quarterly data)
    
    # Test Case 1: Close observations with varying window sizes
    y_time_close = torch.tensor([1920.1, 1922.5])  # Only 2.4 years apart
    print("\n--- Test Case 1: Close observations y_time=[1920.1, 1922.5] ---")
    
    for dt in [1.0, 3.0, 5.0, 8.0, 12.0, 18.0, 25.0, 30.0]:
        avg_vals, valid_times = average_to_observation_times(x_historical, time_historical, y_time_close, dt)
        print(f"dt={dt:4.1f}: Valid obs: {len(valid_times)}/2, Values: {avg_vals.numpy() if len(avg_vals) > 0 else 'None'}")
        
        # Check expected behavior
        if dt < 1.5:  # Very small windows - might miss some data
            pass  # Could have 0, 1, or 2 valid observations
        elif dt >= 5.0:  # Large enough windows - should capture both
            assert len(valid_times) == 2, f"dt={dt} should capture both observations"
    
    # Test Case 2: Very sparse observations across long time period
    y_time_very_sparse = torch.tensor([1905.3, 1918.7, 1923.1, 1935.9, 1944.2])  # Very sparse
    print("\n--- Test Case 2: Very sparse observations across 40 years ---")
    
    for dt in [2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 35.0]:
        avg_vals, valid_times = average_to_observation_times(x_historical, time_historical, y_time_very_sparse, dt)
        print(f"dt={dt:4.1f}: Valid obs: {len(valid_times)}/5")
        assert len(valid_times) == 5, f"All observations should be valid with dt={dt}"
    
    # Test Case 3: Dense cluster of observations
    y_time_cluster = torch.tensor([1925.1, 1925.3, 1925.7, 1925.9, 1926.2, 1926.8])  # Dense cluster in ~1.7 years
    print("\n--- Test Case 3: Dense cluster of observations ---")
    
    for dt in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0]:
        avg_vals, valid_times = average_to_observation_times(x_historical, time_historical, y_time_cluster, dt)
        overlapping = "Yes" if dt >= 2.0 else "Minimal"
        print(f"dt={dt:4.1f}: Valid obs: {len(valid_times)}/6, Overlapping windows: {overlapping}")
    
    # Test Case 4: Edge case observations near data boundaries
    x_boundary_test = torch.linspace(1, 100, 100)
    time_boundary_test = torch.linspace(1950, 1999.75, 100)  # 1950-1999, quarterly
    y_time_edges = torch.tensor([1949.9, 1950.1, 1999.8, 2000.2])  # At and beyond boundaries
    print("\n--- Test Case 4: Observations at data boundaries ---")
    
    for dt in [0.5, 1.0, 2.0, 5.0, 10.0]:
        avg_vals, valid_times = average_to_observation_times(x_boundary_test, time_boundary_test, y_time_edges, dt)
        print(f"dt={dt:4.1f}: Valid obs: {len(valid_times)}/4, Times: {valid_times.numpy() if len(valid_times) > 0 else 'None'}")
    
    # Test Case 5: Irregular spacing with varying window sizes (stress test)
    y_time_irregular = torch.tensor([1910.7, 1913.2, 1913.4, 1920.8, 1921.0, 1935.6, 1940.1, 1940.3])
    print("\n--- Test Case 5: Complex irregular spacing ---")
    
    for dt in [1.0, 2.5, 5.0, 8.0, 12.0, 20.0]:
        avg_vals, valid_times = average_to_observation_times(x_historical, time_historical, y_time_irregular, dt)
        print(f"dt={dt:4.1f}: Valid obs: {len(valid_times)}/8")
        
        # Check that all should be valid for large enough windows
        if dt >= 5.0:
            assert len(valid_times) == 8, f"All observations should be valid with dt={dt}"
    
    # Test Case 6: 2D data with challenging observation patterns
    x_2d_challenge = torch.randn(150, 10)  # 150 time points, 10 dimensions
    time_2d_challenge = torch.linspace(1875, 1999, 150)  # 125 years
    y_time_2d_challenge = torch.tensor([1880.1, 1882.7, 1920.3, 1922.1, 1960.8, 1990.5])
    print("\n--- Test Case 6: 2D data with challenging patterns ---")
    
    for dt in [3.0, 8.0, 15.0, 25.0]:
        avg_vals, valid_times = average_to_observation_times(x_2d_challenge, time_2d_challenge, y_time_2d_challenge, dt)
        print(f"dt={dt:4.1f}: Valid obs: {len(valid_times)}/6, Output shape: {avg_vals.shape if len(avg_vals) > 0 else 'Empty'}")
    
    # Test Case 7: Window size transitions (critical dt values)
    y_time_transition = torch.tensor([1920.1, 1922.5, 1925.0])  # Test the example from prompt
    print("\n--- Test Case 7: Window size transitions for [1920.1, 1922.5, 1925.0] ---")
    
    # Test around critical dt values where behavior changes
    critical_dts = [1.0, 2.4, 2.5, 4.8, 5.0, 9.8, 10.0, 15.0, 20.0, 30.0]
    for dt in critical_dts:
        avg_vals, valid_times = average_to_observation_times(x_historical, time_historical, y_time_transition, dt)
        print(f"dt={dt:4.1f}: Valid obs: {len(valid_times)}/3, Values: {[f'{v:.3f}' for v in avg_vals.numpy()] if len(avg_vals) > 0 else 'None'}")
    
    # Test Case 8: Very large dt with sparse observations
    y_time_massive_window = torch.tensor([1915.5, 1930.2, 1945.8])
    print("\n--- Test Case 8: Massive window sizes ---")
    
    for dt in [40.0, 60.0, 80.0, 100.0]:  # Extremely large windows
        avg_vals, valid_times = average_to_observation_times(x_historical, time_historical, y_time_massive_window, dt)
        print(f"dt={dt:5.1f}: Valid obs: {len(valid_times)}/3")
        # With such large windows, all observations should be valid
        assert len(valid_times) == 3, f"All observations should be valid with massive dt={dt}"
    
    # Test Case 9: Single observation with progressive window sizes
    y_time_single_progressive = torch.tensor([1925.0])
    print("\n--- Test Case 9: Single observation with progressive window sizes ---")
    
    window_sizes = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    for dt in window_sizes:
        avg_vals, valid_times = average_to_observation_times(x_historical, time_historical, y_time_single_progressive, dt)
        coverage = len([t for t in time_historical if abs(t - 1925.0) <= dt/2])
        print(f"dt={dt:4.1f}: Valid: {'Yes' if len(valid_times) > 0 else 'No'}, Data points in window: {coverage}")
    
    # Test Case 10: Stress test with many observations and varying spacing
    # Create observations with different clustering patterns
    cluster1 = torch.tensor([1905.1, 1905.3, 1905.6])  # Tight cluster
    cluster2 = torch.tensor([1920.1, 1922.5])  # Medium spacing (from prompt)
    cluster3 = torch.tensor([1935.2, 1936.8, 1938.5, 1940.1])  # Loose cluster
    isolated = torch.tensor([1950.7])  # Isolated observation
    y_time_mixed = torch.cat([cluster1, cluster2, cluster3, isolated])
    
    print("\n--- Test Case 10: Mixed clustering patterns ---")
    print(f"Observation times: {y_time_mixed.numpy()}")
    
    for dt in [1.0, 2.0, 3.0, 5.0, 8.0, 15.0, 25.0]:
        avg_vals, valid_times = average_to_observation_times(x_historical, time_historical, y_time_mixed, dt)
        print(f"dt={dt:4.1f}: Valid obs: {len(valid_times)}/10")
    
    print("✓ Challenging scenarios tests completed\n")

def test_extreme_window_combinations():
    """Test extreme combinations with specific observation patterns and dt ranges."""
    print("Testing extreme window combinations...")
    
    # Setup: Dense climate data covering 1900-1950
    x_climate = torch.sin(torch.linspace(0, 20*np.pi, 400)) + 0.05 * torch.randn(400)  # Dense sinusoidal data
    time_climate = torch.linspace(1900, 1950, 400)  # Monthly resolution (4 per year * 50 years)
    
    # SCENARIO 1: The specific example from prompt - [1920.1, 1922.5] with dt 5-30
    y_time_specific = torch.tensor([1920.1, 1922.5])
    print("\n=== SCENARIO 1: y_time=[1920.1, 1922.5] with dt 5-30 ===")
    
    dt_range_1 = [5, 7, 10, 12, 15, 18, 20, 22, 25, 28, 30]
    for dt in dt_range_1:
        avg_vals, valid_times = average_to_observation_times(x_climate, time_climate, y_time_specific, dt)
        window_overlap = "OVERLAP" if dt > 2.4 else "NO OVERLAP"
        
        if len(avg_vals) > 0:
            val_str = f"[{avg_vals[0].item():.3f}" + (f", {avg_vals[1].item():.3f}]" if len(avg_vals) > 1 else "]")
        else:
            val_str = "[]"
            
        print(f"dt={dt:2d}: Valid={len(valid_times)}/2, Values={val_str}, Windows: {window_overlap}")
    
    # SCENARIO 2: Triplet close observations
    y_time_triplet = torch.tensor([1925.2, 1926.8, 1928.1])  # ~1.6 and ~1.3 years apart
    print(f"\n=== SCENARIO 2: y_time={y_time_triplet.numpy()} with dt 2-25 ===")
    
    dt_range_2 = [2, 3, 4, 5, 7, 10, 12, 15, 18, 20, 25]
    for dt in dt_range_2:
        avg_vals, valid_times = average_to_observation_times(x_climate, time_climate, y_time_triplet, dt)
        print(f"dt={dt:2d}: Valid={len(valid_times)}/3, Avg_values={[f'{v.item():.3f}' for v in avg_vals]}")
    
    # SCENARIO 3: Very close quadruple observations (sub-annual resolution)
    y_time_quad = torch.tensor([1930.1, 1930.4, 1930.7, 1930.95])  # 0.3, 0.3, 0.25 years apart
    print(f"\n=== SCENARIO 3: Sub-annual spacing {y_time_quad.numpy()} ===")
    
    dt_range_3 = [0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 10.0]
    for dt in dt_range_3:
        avg_vals, valid_times = average_to_observation_times(x_climate, time_climate, y_time_quad, dt)
        print(f"dt={dt:4.1f}: Valid={len(valid_times)}/4")
    
    # SCENARIO 4: Extreme multi-scale observations
    y_time_multi = torch.tensor([1910.5, 1911.2, 1918.8, 1925.3, 1925.6, 1940.1])
    print(f"\n=== SCENARIO 4: Multi-scale observations {y_time_multi.numpy()} ===")
    
    dt_range_4 = [1, 2, 4, 6, 8, 10, 15, 20, 25, 30, 40]
    for dt in dt_range_4:
        avg_vals, valid_times = average_to_observation_times(x_climate, time_climate, y_time_multi, dt)
        gaps = []
        for i in range(1, len(y_time_multi)):
            gaps.append(y_time_multi[i] - y_time_multi[i-1])
        print(f"dt={dt:2d}: Valid={len(valid_times)}/6 (gaps: {[f'{g.item():.1f}' for g in gaps]})")
    
    # SCENARIO 5: Boundary stress test
    x_boundary_stress = torch.linspace(0, 100, 200)  # Linear data
    time_boundary_stress = torch.linspace(1850, 1950, 200)
    y_time_boundary = torch.tensor([1849.5, 1850.2, 1949.8, 1950.5])  # At boundaries
    print(f"\n=== SCENARIO 5: Boundary stress test {y_time_boundary.numpy()} ===")
    
    dt_range_5 = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    for dt in dt_range_5:
        avg_vals, valid_times = average_to_observation_times(x_boundary_stress, time_boundary_stress, y_time_boundary, dt)
        boundary_status = []
        for obs_time in y_time_boundary:
            if obs_time < time_boundary_stress[0] or obs_time > time_boundary_stress[-1]:
                boundary_status.append("OUT")
            else:
                boundary_status.append("IN")
        print(f"dt={dt:5.1f}: Valid={len(valid_times)}/4, Boundary status: {boundary_status}")
    
    # SCENARIO 6: Dense cluster analysis
    y_time_dense_cluster = torch.tensor([1920.0, 1920.2, 1920.5, 1920.7, 1921.1, 1921.5])
    print(f"\n=== SCENARIO 6: Dense cluster {y_time_dense_cluster.numpy()} ===")
    
    dt_range_6 = [0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0]
    for dt in dt_range_6:
        avg_vals, valid_times = average_to_observation_times(x_climate, time_climate, y_time_dense_cluster, dt)
        
        # Calculate which observations should have overlapping windows
        overlaps = 0
        for i in range(len(y_time_dense_cluster)):
            for j in range(i+1, len(y_time_dense_cluster)):
                gap = y_time_dense_cluster[j] - y_time_dense_cluster[i]
                if gap < dt:  # Windows overlap if gap < dt
                    overlaps += 1
        
        print(f"dt={dt:4.1f}: Valid={len(valid_times)}/6, Expected overlaps: {overlaps}")
    
    # SCENARIO 7: Pathological case - extremely large windows
    y_time_pathological = torch.tensor([1920.1, 1922.5, 1925.0, 1930.5])
    print(f"\n=== SCENARIO 7: Pathological large windows {y_time_pathological.numpy()} ===")
    
    dt_range_7 = [50, 75, 100, 150, 200, 500, 1000]
    for dt in dt_range_7:
        avg_vals, valid_times = average_to_observation_times(x_climate, time_climate, y_time_pathological, dt)
        
        # All observations should be valid with such large windows
        total_data_span = time_climate[-1] - time_climate[0]
        print(f"dt={dt:4d}: Valid={len(valid_times)}/4, dt/data_span ratio: {dt/total_data_span.item():.2f}")
        
        # With extremely large windows, all observations should be valid
        if dt >= total_data_span:
            assert len(valid_times) == 4, f"All observations should be valid with dt={dt}"
    
    # SCENARIO 8: 2D stress test with challenging observations
    x_2d_stress = torch.randn(300, 15)  # 300 time points, 15 dimensions
    time_2d_stress = torch.linspace(1850, 1950, 300)
    y_time_2d_stress = torch.tensor([1870.1, 1872.5, 1920.3, 1922.8, 1945.1])
    print(f"\n=== SCENARIO 8: 2D stress test {y_time_2d_stress.numpy()} ===")
    
    dt_range_8 = [3, 6, 10, 15, 20, 30, 50]
    for dt in dt_range_8:
        avg_vals, valid_times = average_to_observation_times(x_2d_stress, time_2d_stress, y_time_2d_stress, dt)
        
        if len(avg_vals) > 0:
            # Check that output has correct dimensionality
            assert avg_vals.shape[1] == 15, f"Wrong output dimensions: {avg_vals.shape}"
            avg_magnitude = torch.mean(torch.abs(avg_vals))
            print(f"dt={dt:2d}: Valid={len(valid_times)}/5, Output shape={avg_vals.shape}, Avg magnitude: {avg_magnitude:.3f}")
        else:
            print(f"dt={dt:2d}: Valid=0/5, Output shape=Empty")
    
    # SCENARIO 9: Random sparse observations
    np.random.seed(42)  # For reproducibility
    random_times = torch.tensor(sorted(np.random.uniform(1905, 1945, 8)))
    print(f"\n=== SCENARIO 9: Random sparse observations ===")
    print(f"Times: {random_times.numpy()}")
    
    dt_range_9 = [1, 3, 5, 8, 12, 18, 25, 35]
    for dt in dt_range_9:
        avg_vals, valid_times = average_to_observation_times(x_climate, time_climate, random_times, dt)
        print(f"dt={dt:2d}: Valid={len(valid_times)}/8")
    
    # SCENARIO 10: Edge case with identical observation times
    y_time_identical = torch.tensor([1925.0, 1925.0, 1925.0])  # Identical times
    print(f"\n=== SCENARIO 10: Identical observation times {y_time_identical.numpy()} ===")
    
    dt_range_10 = [0.1, 1.0, 5.0, 10.0]
    for dt in dt_range_10:
        avg_vals, valid_times = average_to_observation_times(x_climate, time_climate, y_time_identical, dt)
        # Should return 3 identical values (one for each observation, even though times are identical)
        print(f"dt={dt:4.1f}: Valid={len(valid_times)}/3, Unique values: {len(torch.unique(avg_vals)) if len(avg_vals) > 0 else 0}")
    
    print("✓ Extreme window combinations tests completed\n")

if __name__ == "__main__":
    run_all_tests()