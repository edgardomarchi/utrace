from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_california_housing
#from ucimlrepo import fetch_ucirepo

FloatArray = NDArray[np.float64]


def regression_function(x: FloatArray) -> FloatArray:
    """
    Evaluate the undelying regression function.
    
    Parameters
    ----------
        x : ndarray, shape (n_samples, 1)
            Input Observations.
            
    Returns
    -------
        y : ndarray, shape (n_samples,)
            Noise-free regression targets.
    """
    x = np.asarray(x, dtype = float).reshape(-1)
    return np.sin(x) + 0.5*x**2 - 0.1*x

def regression_model(x: FloatArray) -> FloatArray:
    """
    Regression model used to generate predictions.

    Parameters
    ----------
        x : ndarray, shape (n_samples,)
            Input Observations.
                
    Returns
    -------
        f_hat : ndarray, shape (n_samples,)
            The model deliberately misspecified.
    """
    x = np.asarray(x, dtype = float).reshape(-1)
    f_hat = regression_function(x) + 0.3*np.cos(3.0*x)
    return f_hat


def simulate_gaussian(n: int, sigma: float = 0.5, 
                      random_state: int | None = None,
                      ) -> tuple[FloatArray, FloatArray]:
    """
    Simulate regression dataset with Gaussian noise.
    The data-generating process is
    X ~ Uniform(-3, 3)
    Y = f(X) + sigma*Z, where Z ~ Normal(0,1)
    """
    rng = np.random.default_rng(random_state)
    X = rng.uniform(low = -3.0, high = 3.0, size = (n, 1))
    y = regression_function(X)
    noise = sigma*rng.standard_normal(n)

    y = y + noise
    return X, y 

def simulate_mixture(n: int, sigma: tuple[float, float] = (0.5, 0.2), 
                     mix_prob: float = 0.5, random_state: int | None = None,
                     ) -> tuple[FloatArray, FloatArray]:
    """
    Simualte a regression dataset with Gaussian mixture noise.
    The noise distribution is
        Z ~ Normal(0, sigma[0]^2), with probability mix_prob
        Z ~ Normal(0, sigma[1]^2), otherwise.
    """
    rng = np.random.default_rng(random_state)
    
    X = rng.uniform(low = -3.0, high = 3.0, size = (n, 1))
    y = regression_function(X)
    p = rng.random(n) < mix_prob
    noise = np.where(p, sigma[0]*rng.standard_normal(n),
                     sigma[1]*rng.standard_normal(n))
    y = y + noise
    return X, y

def simulate_heteroskedastic(n: int, random_state: int | None = None,
                             ) -> tuple[FloatArray, FloatArray]:
    """
    Simulate a regression dataset with heteroskedastic Gaussian noise.
    The noise standard deviation is
        sigma(X) = 0.2+0.3*|X|
    """
    rng = np.random.default_rng(random_state)
    X = rng.uniform(low = -3.0, high = 3.0, size = (n, 1))
    y = regression_function(X)
    noise_std = 0.2 + 0.3*np.abs(X[:, 0])
    noise = noise_std*rng.standard_normal(n)
    y = y + noise
    return X, y 

def simulate_laplace(n: int, sigma: float = 0.25, random_state: int | None = None,
                     ) -> tuple[FloatArray, FloatArray]:
    """
    Generate a regression dataset with Laplace-distributed noise.
    Z ~ Laplace(0, b) where b is teh scale parameter and 
    sigma^2 = 2*b^2
    """
    rng = np.random.default_rng(random_state)
    X = rng.uniform(low = -3.0, high = 3.0, size = (n, 1))
    y = regression_function(X)
    scale = sigma/np.sqrt(2)
    noise = rng.laplace(loc = 0.0, scale = scale, size = n)
    y = y + noise
    return X, y


def generate_regression_dataset(n: int, noise_type: str = "gaussian",
                                random_state: int | None = None,
                                **noise_kwargs,
                                ) -> tuple[FloatArray, FloatArray, FloatArray]:
    """
    Generate a synthetic regression dataset and model predictions.
    The underlying regression functions is
    
        f(x) = sin(x) + 0.5*x^2 - 0.1*x
        
    The prediction model is deliberately misspecified
    
        f_hat(x) = f(x) + 0.03*cos(3*x)
        
    Parameters
    ----------
        n : int
            Number of observations.
            
        noise_type : {"gaussian", "heteroscedastic", "laplace", "mixture"}
            Noise Distribution, default = "gaussian" 
                
        random_state : int or None
            Random seed.

        **noise_kwargs
            Additional arguments passed to the selected simulator.
            
    Returns
    -------
        X : ndarray, shape (n_samples, 1)
            Input observations.
            
        y : ndarray, shape (n_samples,)
            Noisy target values.
            
        y_hat : ndarray, shape (n_samples,)
            Predictions from the regression model.
    """
    simulators = {
        "gaussian": simulate_gaussian,
        "mixture" : simulate_mixture,
        "heteroskedastic": simulate_heteroskedastic,
        "laplace": simulate_laplace
    }
    if noise_type not in simulators:
        raise ValueError(
            f"Unknown noise_type ' {noise_type}'. "
            f"Available options: {list(simulators)}."
        )

    X, y = simulators[noise_type](n = n, random_state = random_state,
                                  **noise_kwargs)

    y_hat = regression_model(X)

    return X, y, y_hat


def load_uci_dataset(dataset_name: str) -> tuple[FloatArray, FloatArray]:
    """
    Fetches and preprocess standard regression benchmarks datasets.

    Supported datasets
    ------------------
        concrete : Concrete Compressive Strength (UCI ID 165)
        housing  : California Housing
        wine     : Wine Quality (UCI ID 186)
        bike     : Bike Sharing (UCI ID 275)

    Returns
    -------
        X : ndarray
            Standarized features

        y : ndarray
            Regession targets.
    """

    try: 
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        fetch_ucirepo = None


    if dataset_name == "concrete":
        if fetch_ucirepo is None:
            raise ImportError(
                "Install ucimlrepo to load the concrete dataset."
            )
        # Concrete Compressive Strength (ID = 165)
        data = fetch_ucirepo(id = 165)
        
        X = data.data.features.values
        y = data.data.targets.values.flatten()

    elif dataset_name == "housing":
        # California Hosing
        data = fetch_california_housing()
        X = data.data
        y = data.target

    elif dataset_name == "wine":
        if fetch_ucirepo is None:
            raise ImportError(
                "Install ucimlrepo to load the wine dataset."
            )
        
        # Wine Quality - White and Red combines (ID = 186)
        data = fetch_ucirepo(id = 186)
        
        X = data.data.features.values
        y = data.data.targets.values.flatten()

    elif dataset_name == "bike":
        if fetch_ucirepo is None:
            raise ImportError(
                "Install ucimlrepo to load the wine dataset."
            )
        # Bike sharing demans (ID = 275)
        data = fetch_ucirepo(id = 275)
        x_df = data.data.features.copy()
        if 'dteday' in x_df.columns:
            x_df = x_df.drop(columns = ['dteday'])

        X = x_df.values
        y = data.data.targets.values.flatten()

    else:
        raise ValueError(f"Unknown dataset {dataset_name}")

    X = np.asarray(X, dtype = float)
    y = np.asarray(y, dtype = float)

    # Clean NANs is any exist in the raw fetch
    valid_mask = np.isfinite(y) & np.isfinite(X).all(axis = 1)
    
    X = X[valid_mask]
    y = y[valid_mask]

    # Standarize features
    X = StandardScaler().fit_transform(X)
    return X, y 

