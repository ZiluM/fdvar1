import torch
import torch.nn as nn
import numpy as np
from scipy.optimize import minimize
from typing import Callable, Optional, Tuple, Dict, Any, Callable
import warnings

class Paleo4DVar:
    """
    Paleo-4DVar data assimilation implementation using Linear Inverse Model (LIM)
    framework with control variable transformation.
    
            return {
            'v_analysis': v.detach(),
            'success': True,
            'n_iterations': iteration + 1,
            'cost_initial': cost_initial,
            'cost_history': cost_history,
            'message': 'Optimization completed'
            }       
            lementation follows the mathematical formulation described in the 
    documentation, using PyTorch for automatic differentiation and optimization.
    """
    
    def __init__(self, 
                 G: torch.Tensor,
                 Q_d_original: torch.Tensor,
                 C0: torch.Tensor,
                #  R: torch.Tensor,
                #  n_obs_times: Optional[int] = None,
                loss_H: Callable[[torch.Tensor], torch.Tensor],
                 jb_weight: float = 1.0,
                 device: str = 'cpu',
                 dtype: torch.dtype = torch.float64,
                 logger: Optional[Any] = None):
        """
        Initialize the Paleo-4DVar system.
        
        Args:
            G: Propagator matrix (K x K) - discrete-time linear model operator
            Q_d: Model error covariance matrix (K x K) - discrete noise covariance
            C0: Stationary covariance matrix (K x K) - initial state uncertainty
            # observation_operator: Function H(x) that maps state to observations
            # R: Observation error covariance matrix (M x M)
            jb_weight: Multiplicative weight applied to the background term J_b
            device: PyTorch device ('cpu' or 'cuda')
            dtype: PyTorch data type
        """
        self.device = device
        self.dtype = dtype
        self.logger = logger if logger is not None else print
        self.jb_weight = float(jb_weight)
        # Convert arrays to PyTorch tensors
        self.G = torch.tensor(G, device=device, dtype=dtype)
        # --------------------------------------------------
        # Construct Q_d tensor
        # --------------------------------------------------
        Qd = torch.tensor(Q_d_original, device=device, dtype=dtype)

        # --------------------------------------------------
        # Check before symmetrization
        # --------------------------------------------------
        eigvals0 = torch.linalg.eigvalsh(Qd)
        if torch.any(eigvals0 <= 0):
            if logger is not None:
                logger.warning(
                    "Q_d is not positive definite before symmetrization. "
                    f"Minimum eigenvalue: {eigvals0.min().item():.2e}"
                )
                logger.warning(
                    "min/max diag Q_d before symmetrization: "
                    f"{torch.min(torch.diag(Qd)).item():.2e} / {torch.max(torch.diag(Qd)).item():.2e}"
                )

        # --------------------------------------------------
        # 1. Symmetrize (project to symmetric subspace)
        # --------------------------------------------------
        Qd = 0.5 * (Qd + Qd.T)

        # --------------------------------------------------
        # 2. Eigen-decomposition
        # --------------------------------------------------
        w, V = torch.linalg.eigh(Qd)

        # sort descending
        idx = torch.argsort(w, descending=True)
        w = w[idx]
        V = V[:, idx]

        # --------------------------------------------------
        # 3. Identify negative modes
        # --------------------------------------------------
        pos = w > 0
        num_neg = (~pos).sum().item()

        # --------------------------------------------------
        # 4. Truncate negative modes and rescale
        # --------------------------------------------------
        if num_neg > 0:
            if logger is not None:
                logger.warning(
                    f"Q_d has {num_neg} negative eigenvalues; "
                    "applying truncation and rescaling."
                )

            w_pos = w[pos]
            V_pos = V[:, pos]

            trace_old = w.sum()
            trace_pos = w_pos.sum()

            if trace_pos > 0:
                scale = trace_old / trace_pos
                if logger is not None:
                    logger.info(
                        f"Rescaling positive eigenvalues by factor {scale:.4f} "
                        "to preserve trace(Q_d)."
                    )
            else:
                scale = 1.0

            w_new = w_pos * scale
            Qd = (V_pos * w_new) @ V_pos.T
            Qd = 0.5 * (Qd + Qd.T)   # numerical safety

        # --------------------------------------------------
        # Save
        # --------------------------------------------------
        self.Q_d = Qd

        # --------------------------------------------------
        # Final check
        # --------------------------------------------------
        eigvals = torch.linalg.eigvalsh(self.Q_d)

        if logger is not None:
            logger.warning(
                "After correction: min eigenvalue(Q_d) = "
                f"{eigvals.min().item():.2e}"
            )
            logger.warning(
                "min/max diag Q_d after correction: "
                f"{torch.min(torch.diag(self.Q_d)).item():.2e} / {torch.max(torch.diag(self.Q_d)).item():.2e}"
            )
        self.C0 = torch.tensor(C0, device=device, dtype=dtype)
        # Store dimensions
        self.K = self.G.shape[0]  # State dimension (EOF modes)
        def new_loss_H(x_trajectory: torch.Tensor) -> torch.Tensor:
            return loss_H(x_trajectory, logger=logger)
        self.loss_H = new_loss_H

        # Precompute inverse matrices for efficiency
        self.C0_inv = torch.linalg.inv(self.C0)
        self.Q_d_inv = torch.linalg.inv(self.Q_d)
        
        # Storage for current assimilation window
        self.N_t = None  # Number of time steps
        
    
    def transform_control_to_state_fast(self, v: torch.Tensor, N_t: int) -> torch.Tensor:
        """
        Fast vectorized control-to-state transformation using batch operations.
        
        This method is optimized for PyTorch and uses minimal loops while
        being memory efficient.
        
        Args:
            v: Control vector (initial state + noise increments)
            N_t: Number of time steps
            
        Returns:
            State trajectory x = U*v
        """
        # Reshape control vector 
        v_reshaped = v.reshape(N_t, self.K)
        x0 = v_reshaped[0]  # Initial state
        
        # Initialize state trajectory
        x = torch.zeros(N_t, self.K, device=self.device, dtype=self.dtype)
        x[0] = x0
        
        # Sequential computation with vectorized operations
        # This is actually optimal for LIM dynamics due to the recurrence relation
        # x[i] = G @ x[i-1] + n[i-1] can't be easily vectorized beyond this
        for i in range(1, N_t):
            x[i] = torch.mv(self.G, x[i-1]) + v_reshaped[i]
        
        return x.flatten() # attention: original shape is (N_t, K)
    
    def cost_function(self, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the 4D-Var cost function J(v).
        
        J(v) = 0.5 * v^T * B_v^(-1) * v + 
               0.5 * [y - H(Uv)]^T * R^(-1) * [y - H(Uv)]
        
        
        Args:
            v: Control vector (initial state + noise increments)
            loss_H: Function to compute observation term of the cost function
            
        Returns:
            Scalar cost function value
        """
        # Background term: 0.5 * v^T * B_v^(-1) * v
        # Since B_v is block-diagonal, this simplifies to:
        # 0.5 * [x0^T * C0^(-1) * x0 + sum_{i=1}^{N_t-1} n_i^T * Q_d^(-1) * n_i]
        v_reshaped = v.reshape(self.N_t, self.K)
        x0 = v_reshaped[0]  # Initial state
        
        # Initial state term: 0.5 * x0^T * C0^(-1) * x0
        J_b = 0.5 * torch.dot(x0, torch.mv(self.C0_inv, x0))
        
        # Noise terms: 0.5 * sum_{i=1}^{N_t-1} n_i^T * Q_d^(-1) * n_i
        # Fully vectorized computation using batch matrix multiplication
        if self.N_t > 1:
            noise_terms = v_reshaped[1:]  # Shape: (N_t-1, K)
            # Apply Q_d^(-1) to all noise terms at once: (N_t-1, K) @ (K, K) -> (N_t-1, K)
            Qd_inv_noise = torch.mm(noise_terms, self.Q_d_inv.T)  # Broadcasting
            # Compute element-wise product and sum: sum_i n_i^T * Q_d^(-1) * n_i
            J_b += 0.5 * torch.sum(noise_terms * Qd_inv_noise)
        
        # Transform control vector to state trajectory
        x_trajectory = self.transform_control_to_state_fast(v, self.N_t)
        
        # Extract states at observation times and apply observation operator
        # y_model = self.H(x_trajectory, obs_times)
        
        # Observation term using block-diagonal R structure
        # Instead of forming huge R_inv matrix, compute sum of individual terms
        # innovation = y_obs - y_model
        # n_obs_times = len(obs_times)
        
        # Reshape innovation to (n_obs_times, M) and compute sum of R^(-1) operations
        # innovation_reshaped = innovation.reshape(n_obs_times, self.M)
        # J_o = 0.0
        # for i in range(n_obs_times):
            # innov_i = innovation_reshaped[i]
            # J_o += 0.5 * torch.dot(innov_i, torch.mv(self.R_inv, innov_i))
        loss_H = self.loss_H
        J_o = loss_H(x_trajectory)
        
        J_b_weighted = self.jb_weight * J_b
        return J_b_weighted + J_o, J_b_weighted, J_o

    def cost_function_gradient(self, v: torch.Tensor) -> torch.Tensor:
        """
        Compute the gradient of the cost function with respect to v.
        
        Uses PyTorch's automatic differentiation.
        
        Args:
            v: Control vector
            y_obs: Observation vector  
            obs_times: Time indices for observations
            
        Returns:
            Gradient vector
        """
        v_var = v.clone().detach().requires_grad_(True)
        loss_H = self.loss_H
        cost,_,_ = self.cost_function(v_var)
        cost.backward()
        return v_var.grad
    
    def assimilate(self, 
                #    y_obs: torch.Tensor,
                #    obs_times: torch.Tensor,
                # loss_H: Callable[[torch.Tensor], torch.Tensor] ,
                N_t: int,
                x0_background: Optional[torch.Tensor] = None,
                optimizer: str = 'LBFGS',
                max_iter: int = 1000,
                tolerance: float = 1e-6) -> Dict[str, Any]:
        """
        Perform 4D-Var data assimilation.
        
        Args:
            y_obs: Observation vector
            obs_times: Time indices for observations (relative to assimilation window)
            N_t: Number of time steps in assimilation window
            x0_background: Background initial state (if None, uses zero)
            optimizer: Optimization algorithm ('LBFGS', 'Adam', 'CG', or 'LCG')
            max_iter: Maximum number of iterations
            tolerance: Convergence tolerance
            
        Returns:
            Dictionary containing analysis results
        """
        self.N_t = N_t
        loss_H = self.loss_H
        # Initialize background control vector
        v_background = torch.zeros(N_t * self.K, device=self.device, dtype=self.dtype)
        
        # Set initial state from background (if provided)
        if x0_background is not None:
            v_background[:self.K] = torch.tensor(x0_background, device=self.device, dtype=self.dtype)
        else:
            # Sample initial state from C0 distribution
            v_background[:self.K] = torch.randn(self.K, device=self.device, dtype=self.dtype) * 0.3
        
        # Noise terms should start at zero (not random) for proper 4D-Var formulation
        # The optimization will find the optimal noise increments
        
        print(f"Background control vector initialized with shape: {v_background.shape}")
        

        
        print(f"Starting optimization with {optimizer}...")
        
        if optimizer == 'Adam':
            result = self._optimize_pytorch(v_background, loss_H,
                                          max_iter, tolerance)
        elif optimizer == 'LBFGS':
            result = self._optimize_pytorch_LBFGS(v_background, loss_H, 
                                          max_iter, tolerance)
        elif optimizer == 'CG':
            result = self._optimize_pytorch_CG(v_background, loss_H,
                                          max_iter, tolerance)
        elif optimizer == 'LCG':
            result = self._optimize_pytorch_LCG(v_background, loss_H,
                                          max_iter, tolerance)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer}")
        
        # Transform optimal control vector to state trajectory
        v_analysis = result['v_analysis']
        x_analysis = self.transform_control_to_state_fast(v_analysis, N_t)
        
        # Reshape to (N_t, K) for easier interpretation
        x_analysis = x_analysis.reshape(N_t, self.K)
        loss_a, loss_b, loss_o = self.cost_function(v_analysis)
        result.update({
            'x_analysis': x_analysis.detach().cpu().numpy(),
            'v_analysis': v_analysis.detach().cpu().numpy(),
            'cost_final': [loss_a.item(), loss_b.item(), loss_o.item()]
        })
        
        return result

    def _optimize_pytorch(self, v_init: torch.Tensor, loss_H: Callable[[torch.Tensor], torch.Tensor], max_iter: int,
                         tolerance: float, optimizer: str = 'Adam') -> Dict[str, Any]:
        """Optimize using PyTorch's Adam optimizer."""
        
        v = v_init.clone().detach().requires_grad_(True)
        if optimizer == 'Adam':
            # optimizer = torch.optim.Adam([v], lr=1e-3, betas=(0.9, 0.9), eps=1e-7)
            optimizer = torch.optim.Adam([v], lr=1e-4, betas=(0.9, 0.999), eps=1e-8)


        cost_history = []
        cost_initial = self.cost_function(v)[0].item()

        for iteration in range(max_iter):
            optimizer.zero_grad()
            cost, cost_b, cost_o = self.cost_function(v)
            cost.backward()
            optimizer.step()
            
            cost_val = cost.item()
            cost_history.append(cost_val)
            
            if iteration > 0 and abs(cost_history[-2] - cost_val) < tolerance:
                print(f"Converged after {iteration + 1} iterations")
                break
                
            if iteration % 1 == 0:
                print(f"Iteration {iteration}: Cost = {cost_val:.6e}, Cost_b = {cost_b:.6e}, Cost_o = {cost_o:.6e}")
                # print gpu memory usage
                print(torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else "N/A")

        return {
            'v_analysis': v.detach(),
            'success': True,
            'n_iterations': iteration + 1,
            'cost_initial': cost_initial,
            'cost_history': cost_history,
                        'message': 'Optimization completed'
        }
    def _optimize_pytorch_LBFGS(self, v_init: torch.Tensor, loss_H: Callable[[torch.Tensor], torch.Tensor], max_iter: int,
                         tolerance: float) -> Dict[str, Any]:
        """Optimize using PyTorch's LBFGS optimizer.
        
        Parameter choices explained:
        - lr=1.0: LBFGS computes its own step size, lr=1.0 is standard
        - max_iter=20: Sub-iterations per step (trade-off: accuracy vs speed)
        - history_size=100: Memory for Hessian approximation (more = better convergence)
        - line_search_fn="strong_wolfe": Robust line search (ensures sufficient decrease)
        
        Alternative parameter sets:
        - Fast/Memory-efficient: max_iter=10, history_size=10, line_search_fn=None
        - High-accuracy: max_iter=50, history_size=200, line_search_fn="strong_wolfe"
        - Balanced (current): max_iter=20, history_size=100, line_search_fn="strong_wolfe"
        """
        
        v = v_init.clone().detach().requires_grad_(True)
        
        # Current parameters: Balanced approach
        optimizer = torch.optim.LBFGS([v], 
                                    lr=1.0,                    # Standard for LBFGS
                                    max_iter=20,               # 10-50 typical range
                                    history_size=100,          # 10-200 typical range 
                                    line_search_fn="strong_wolfe")  # Robust line search for better convergence
                                    # line_search_fn=None)  # None/"strong_wolfe"
        
        # Alternative parameter sets you can try:
        # For faster/less memory:
        # optimizer = torch.optim.LBFGS([v], lr=1.0, max_iter=10, history_size=10, line_search_fn=None)
        
        # For higher accuracy (slower):
        # optimizer = torch.optim.LBFGS([v], lr=1.0, max_iter=50, history_size=200, line_search_fn="strong_wolfe")
        logger = self.logger 

        cost_initial, cost_b_initial, cost_o_initial = self.cost_function(v)
        cost_initial = cost_initial.item()
        cost_b_initial = cost_b_initial.item()
        cost_o_initial = cost_o_initial.item()
        cost_history = [cost_initial]
        cost_b_history = [cost_b_initial]
        cost_o_history = [cost_o_initial]

        def closure():
            optimizer.zero_grad()
            loss, loss_b, loss_o = self.cost_function(v)
            loss.backward()
            return loss
        
        for iteration in range(max_iter):
            # Perform optimization step
            loss = optimizer.step(closure)
            
            # Get current cost value
            with torch.no_grad():
                current_cost, cost_b, cost_o = self.cost_function(v)
                cost_val = current_cost.item()
                cost_history.append(cost_val)
                cost_b_history.append(cost_b.item())
                cost_o_history.append(cost_o.item())
            
            # Check convergence
            if iteration > 20 and abs(cost_history[-2] - cost_val) < tolerance:
                logger.info(f"Converged after {iteration + 1} iterations")
                break
                
            if iteration % 1 == 0:
                logger.info(f"Iteration {iteration}: Cost = {cost_val:.6e}, Cost_b = {cost_b.item():.6e}, Cost_o = {cost_o.item():.6e}")
                if torch.cuda.is_available():
                    logger.info(f"GPU Memory: {torch.cuda.memory_allocated() / 1e6:.1f} MB")
        # compare cost history to initial cost
        if cost_history:
            cost_reduction = (cost_initial - cost_history[-1]) / cost_initial * 100
            logger.info(f"Cost reduction: {cost_reduction:.2f}%")

        return {
            'v_analysis': v.detach(),
            'success': True,
            'n_iterations': iteration + 1,
            'cost_initial': cost_initial,
            'cost_history': cost_history,
            'cost_b_history': cost_b_history,
            'cost_o_history': cost_o_history,
            'message': 'Optimization completed'
        }

    def _optimize_pytorch_CG(self, v_init: torch.Tensor, loss_H: Callable[[torch.Tensor], torch.Tensor], max_iter: int,
                         tolerance: float) -> Dict[str, Any]:
        """Optimize using fixed-step nonlinear Conjugate Gradient (Fletcher-Reeves style)."""
        # del loss_H
        logger = self.logger
        ddr = 1e-3
        eps = 1e-18

        def log_info(msg: str) -> None:
            if hasattr(logger, "info"):
                logger.info(msg)
            else:
                print(msg)

        def evaluate_cost_grad(v_in: torch.Tensor) -> Tuple[float, float, float, torch.Tensor]:
            v_var = v_in.clone().detach().requires_grad_(True)
            cost, cost_b, cost_o = self.cost_function(v_var)
            grad = torch.autograd.grad(cost, v_var, create_graph=False)[0].detach()
            return cost.item(), cost_b.item(), cost_o.item(), grad

        v = v_init.clone().detach()
        cost, cost_b, cost_o, grad = evaluate_cost_grad(v)

        cost_initial = cost
        cost_history = [cost]
        cost_b_history = [cost_b]
        cost_o_history = [cost_o]

        Jgo = grad.clone()
        Jcgo = grad.clone()

        for iteration in range(max_iter):
            grad_norm = torch.norm(grad).item()
            if grad_norm < tolerance:
                log_info(f"Converged after {iteration} iterations (grad_norm={grad_norm:.3e})")
                break

            if iteration == 0:
                Jcg = grad
                beta = 0.0
            else:
                denom = max(torch.dot(Jgo, Jgo).item(), eps)
                beta = torch.dot(grad, grad).item() / denom
                if beta < 0.0 or not np.isfinite(beta):
                    beta = 0.0
                Jcg = grad + beta * Jcgo

            with torch.no_grad():
                v = (v - ddr * Jcg).detach()

            new_cost, new_cost_b, new_cost_o, new_grad = evaluate_cost_grad(v)
            cost_history.append(new_cost)
            cost_b_history.append(new_cost_b)
            cost_o_history.append(new_cost_o)

            if abs(cost - new_cost) < tolerance:
                log_info(f"Converged after {iteration + 1} iterations")
                cost = new_cost
                cost_b = new_cost_b
                cost_o = new_cost_o
                grad = new_grad
                break

            log_info(
                f"Iteration {iteration}: Cost = {new_cost:.6e}, Cost_b = {new_cost_b:.6e}, "
                f"Cost_o = {new_cost_o:.6e}, GradNorm = {grad_norm:.6e}, beta = {beta:.3e}, lr = {ddr:.1e}"
            )

            Jgo = grad
            Jcgo = Jcg
            cost = new_cost
            cost_b = new_cost_b
            cost_o = new_cost_o
            grad = new_grad

        if cost_history:
            cost_reduction = (cost_initial - cost_history[-1]) / max(cost_initial, eps) * 100
            log_info(f"Cost reduction: {cost_reduction:.2f}%")

        return {
            'v_analysis': v.detach(),
            'success': True,
            'n_iterations': len(cost_history) - 1,
            'cost_initial': cost_initial,
            'cost_history': cost_history,
            'cost_b_history': cost_b_history,
            'cost_o_history': cost_o_history,
            'message': 'Optimization completed'
        }

    def _optimize_pytorch_LCG(self, v_init: torch.Tensor, loss_H: Callable[[torch.Tensor], torch.Tensor], max_iter: int,
                         tolerance: float) -> Dict[str, Any]:
        """Optimize using linear Conjugate Gradient for (approximately) quadratic objectives."""
        del loss_H
        logger = self.logger

        def log_info(msg: str) -> None:
            if hasattr(logger, "info"):
                logger.info(msg)
            else:
                print(msg)

        def evaluate_cost_grad(v_in: torch.Tensor) -> Tuple[float, float, float, torch.Tensor]:
            v_var = v_in.clone().detach().requires_grad_(True)
            cost, cost_b, cost_o = self.cost_function(v_var)
            grad = torch.autograd.grad(cost, v_var, create_graph=False)[0].detach()
            return cost.item(), cost_b.item(), cost_o.item(), grad

        def apply_hessian(v_in: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
            v_var = v_in.clone().detach().requires_grad_(True)
            loss = self.cost_function(v_var)[0]
            grad = torch.autograd.grad(loss, v_var, create_graph=True)[0]
            hvp = torch.autograd.grad(grad, v_var, grad_outputs=vec, retain_graph=False)[0]
            return hvp.detach()

        v = v_init.clone().detach()
        cost, cost_b, cost_o, grad = evaluate_cost_grad(v)

        cost_initial = cost
        cost_history = [cost]
        cost_b_history = [cost_b]
        cost_o_history = [cost_o]

        # Linear CG form: solve A v = b via minimizing quadratic J(v).
        # Here residual is defined as r = b - A v = -grad(J).
        residual = -grad
        direction = residual.clone()
        eps = 1e-18

        for iteration in range(max_iter):
            grad_norm = torch.norm(-residual).item()
            if grad_norm < tolerance:
                log_info(f"Converged after {iteration} iterations (grad_norm={grad_norm:.3e})")
                break

            rtr = torch.dot(residual, residual).item()
            Ad = apply_hessian(v, direction)
            dAd = torch.dot(direction, Ad).item()
            if dAd <= eps:
                log_info(
                    f"Stopping at iteration {iteration}: non-positive curvature d^T A d = {dAd:.3e}. "
                    "Linear CG requires SPD Hessian."
                )
                break

            alpha = rtr / dAd
            v = (v + alpha * direction).detach()
            new_cost, new_cost_b, new_cost_o, new_grad = evaluate_cost_grad(v)
            new_residual = -new_grad

            cost_history.append(new_cost)
            cost_b_history.append(new_cost_b)
            cost_o_history.append(new_cost_o)

            if abs(cost - new_cost) < tolerance:
                log_info(f"Converged after {iteration + 1} iterations")
                cost = new_cost
                cost_b = new_cost_b
                cost_o = new_cost_o
                residual = new_residual
                break

            new_rtr = torch.dot(new_residual, new_residual).item()
            beta = new_rtr / max(rtr, eps)
            direction = new_residual + beta * direction
            cost = new_cost
            cost_b = new_cost_b
            cost_o = new_cost_o
            residual = new_residual

            log_info(
                f"Iteration {iteration}: Cost = {cost:.6e}, Cost_b = {cost_b:.6e}, "
                f"Cost_o = {cost_o:.6e}, GradNorm = {grad_norm:.6e}, alpha = {alpha:.3e}"
            )

        if cost_history:
            cost_reduction = (cost_initial - cost_history[-1]) / max(cost_initial, eps) * 100
            log_info(f"Cost reduction: {cost_reduction:.2f}%")

        return {
            'v_analysis': v.detach(),
            'success': True,
            'n_iterations': len(cost_history) - 1,
            'cost_initial': cost_initial,
            'cost_history': cost_history,
            'cost_b_history': cost_b_history,
            'cost_o_history': cost_o_history,
            'message': 'Optimization completed'
        }
