from scipy.linalg import eigh
import numpy as np
import matplotlib.pyplot as plt
import math
import random

def load_and_center_dataset(filename):
    """
    Load dataset from .npy file and center it by subtracting the mean.

    Args:
        filename (str): Path to the .npy file

    Returns:
        numpy.ndarray: Centered dataset (n x d matrix)
    """
    data = np.load(filename).astype(np.float64)      
    mean = data.mean(axis=0, keepdims=True)           
    return data - mean                              
   

def get_covariance(dataset):
    """
    Calculate the sample covariance matrix of the dataset.

    Args:
        dataset (numpy.ndarray): Centered dataset (n x d matrix)

    Returns:
        numpy.ndarray: Covariance matrix (d x d matrix)
    """
    n = dataset.shape[0]
    S = (dataset.T @ dataset) / (n - 1)
    return S


def get_eig(S, k):
    """
    Get the k largest eigenvalues and corresponding eigenvectors.

    Args:
        S (numpy.ndarray): Covariance matrix (d x d)
        k (int): Number of largest eigenvalues/eigenvectors to return

    Returns:
        tuple: (Lambda, U) where Lambda is diagonal matrix of eigenvalues
               and U is matrix of corresponding eigenvectors as columns
    """
    d = S.shape[0]
    assert S.shape == (d, d), "S must be square"
    w, V = eigh(S, subset_by_index=[d - k, d - 1])
    order = np.argsort(w)[::-1]
    w_desc = w[order]
    V_desc = V[:, order]

    Lambda = np.diag(w_desc)
    U = V_desc

    return Lambda, U


def get_eig_prop(S, prop):
    """
    Get eigenvalues and eigenvectors that explain more than prop proportion of variance.

    Args:
        S (numpy.ndarray): Covariance matrix (d x d)
        prop (float): Minimum proportion of variance to explain (0 <= prop <= 1)

    Returns:
        tuple: (Lambda, U) where Lambda is diagonal matrix of eigenvalues
               and U is matrix of corresponding eigenvectors as columns
    """
    d = S.shape[0]
    assert S.shape == (d, d), "S must be square"
    assert 0.0 <= prop <= 1.0, "prop must be in [0, 1]"
    w, V = eigh(S)                  
    total = np.sum(w)
    if total <= 0:
        return np.empty((0, 0)), np.empty((d, 0))
    keep = (w / total) > prop
    if not np.any(keep):
        return np.empty((0, 0)), np.empty((d, 0))
    kept_idx = np.where(keep)[0]
    kept_idx = kept_idx[np.argsort(w[kept_idx])[::-1]]

    w_sel = w[kept_idx]
    V_sel = V[:, kept_idx]

    Lambda = np.diag(w_sel)                 
    U = V_sel                               
    return Lambda, U


def project_and_reconstruct_image(image, U):
    """
    Project image to PCA subspace and reconstruct it back to original dimension.

    Args:
        image (numpy.ndarray): Flattened image vector (d x 1)
        U (numpy.ndarray): Matrix of eigenvectors (d x m)

    Returns:
        numpy.ndarray: Reconstructed image as flattened d x 1 vector
    """
    v = np.asarray(image, dtype=np.float64).reshape(-1)
    if U.size == 0 or U.shape[1] == 0:
        return np.zeros_like(v)
    alpha = U.T @ v
    v_hat = U @ alpha

    return v_hat


def display_image(im_orig_fullres, im_orig, im_reconstructed):
    """
    Display three images side by side: original high-res, original, and reconstructed.

    Args:
        im_orig_fullres (numpy.ndarray): Original high-resolution image
        im_orig (numpy.ndarray): Original low-resolution image
        im_reconstructed (numpy.ndarray): Reconstructed image from PCA

    Returns:
        tuple: (fig, ax1, ax2, ax3) matplotlib figure and axes objects
    """
    fig, (ax1, ax2, ax3) = plt.subplots(figsize=(9,3), ncols=3)
    fig.tight_layout()
    ax1.set_title("Original High Res")
    ax2.set_title("Original")
    ax3.set_title("Reconstructed")
    
    # Reshape full-res image if needed (218x178x3 = 116412 flattened)
    if im_orig_fullres.ndim == 1:
        im_orig_fullres = im_orig_fullres.reshape(218, 178, 3)
    
    ax1.imshow(im_orig_fullres, aspect='equal')
    ax1.axis('off')
    im2 = ax2.imshow(im_orig.reshape(60, 50), aspect='equal', cmap='gray')
    fig.colorbar(im2, ax=ax2)
    im3 = ax3.imshow(im_reconstructed.reshape(60, 50), aspect='equal', cmap='gray')
    fig.colorbar(im3, ax=ax3)

    return fig, ax1, ax2, ax3


# =============================================================================
# N-GRAM LANGUAGE MODEL FUNCTIONS
# =============================================================================

class NGramCharLM:
    """
    N-gram Character Language Model
    
    This class implements an n-gram character-level language model.
    Students should implement the missing methods.
    """
    
    def __init__(self, n=5):
        """
        Initialize the n-gram language model.
        
        Args:
            n (int): The order of the n-gram model (must be >= 1)
        """
        assert n >= 1, "n must be at least 1"
        self.n = n
        self.counts = {}  # dict[str, dict[str, int]] - context -> {char: count}
        self.vocab = set()  # set of all characters seen during training
        self.trained = False
    
    def fit(self, text: str):
        """
        Train the n-gram model on the given text.
        
        Args:
            text (str): Training text
            
        Returns:
            NGramCharLM: self (for method chaining)
        """
        self.vocab = set(text)
        self.counts = {}  
        for i in range(len(text)):
            if self.n > 1:
                start = max(0, i - (self.n - 1))
                ctx = text[start:i]
            else:
                ctx = ""  
            ch = text[i]
            inner = self.counts.get(ctx)
            if inner is None:
                inner = {}
                self.counts[ctx] = inner
            inner[ch] = inner.get(ch, 0) + 1

        self.trained = True
        return self
    
    def _probs_for_context(self, context: str):
        """
        Get probability distribution over next characters for a given context.
        
        Args:
            context (str): The context string
            
        Returns:
            dict[str, float]: Dictionary mapping characters to probabilities
        """
        ctx = context[-(self.n - 1):] if self.n > 1 else ""
        if ctx not in self.counts or not self.vocab:
            return {}
        ctr = self.counts[ctx]       
        total = sum(ctr.values())
        if total == 0:
            return {ch: 0.0 for ch in self.vocab}
        probs = {}
        for ch in sorted(self.vocab):
            probs[ch] = ctr.get(ch, 0) / total
        return probs
    
    def prob(self, s: str) -> float:
        """
        Calculate the probability of a string.
        
        Args:
            s (str): String to calculate probability for
            
        Returns:
            float: Probability of the string
        """
        return math.exp(self.logprob(s))
    
    def logprob(self, s: str) -> float:
        """
        Calculate the log-probability of a string.
        
        Args:
            s (str): String to calculate log-probability for
            
        Returns:
            float: Log-probability of the string
        """
        lp = 0.0
        for i in range(len(s)):
            # Get context for character at position i
            ctx = s[max(0, i - (self.n - 1)):i]
            
            # Get probability of character given context
            p_next = self._probs_for_context(ctx).get(s[i], 0.0)
            
            if p_next <= 0.0:
                return float("-inf")
            
            lp += math.log(p_next)
        
        return lp
    
    def next_char_distribution(self, context: str):
        """
        Get the probability distribution over next characters for given context.
        
        Args:
            context (str): Context string
            
        Returns:
            dict[str, float]: Dictionary mapping characters to probabilities,
                            sorted by probability in descending order
        """
        d = self._probs_for_context(context)
        return dict(sorted(d.items(), key=lambda kv: -kv[1]))

    def generate(self, num_chars: int, seed: str = "") -> str:
        """
        Generate text using the trained model.

        Args:
            num_chars (int): Number of characters to generate
            seed (str): Initial string to start generation

        Returns:
            str: Generated text (seed + num_chars new characters)
        """
        out = list(seed)

        for _ in range(num_chars):
            # Get probability distribution for current context
            dist = self._probs_for_context("".join(out))

            if not dist:
                break

            # Extract characters and probabilities
            chars, probs = zip(*dist.items())

            # Cumulative sampling
            r = random.random()
            s = 0.0
            pick = chars[-1]  # fallback to last character

            for ch, p in zip(chars, probs):
                s += p
                if r <= s:
                    pick = ch
                    break

            out.append(pick)

        return "".join(out)