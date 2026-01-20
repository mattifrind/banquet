import torch
from torch.nn.modules.loss import _Loss
import torch.nn.functional as F

class WeightedL1Loss(_Loss):
    def __init__(self, weights=None):
        super().__init__()

    def forward(self, y_pred, y_true):
        ndim = y_pred.ndim
        dims = list(range(1, ndim))
        loss = F.l1_loss(y_pred, y_true, reduction='none')
        loss = torch.mean(loss, dim=dims)
        weights = torch.mean(torch.abs(y_true), dim=dims)

        loss = torch.sum(loss * weights) / torch.sum(weights)

        return loss


class L1MatchLoss(_Loss):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred, y_true):
        batch_size = y_pred.shape[0]

        y_pred = y_pred.reshape(batch_size, -1)
        y_true = y_true.reshape(batch_size, -1)

        l1_true = torch.mean(torch.abs(y_true), dim=-1)
        l1_pred = torch.mean(torch.abs(y_pred), dim=-1)
        loss = torch.mean(torch.abs(l1_pred - l1_true))

        return loss

class DecibelMatchLoss(_Loss):
    def __init__(self, eps=1e-3):
        super().__init__()

        self.eps = eps

    def forward(self, y_pred, y_true):
        batch_size = y_pred.shape[0]

        y_pred = y_pred.reshape(batch_size, -1)
        y_true = y_true.reshape(batch_size, -1)

        db_true = 10.0 * torch.log10(self.eps + torch.mean(torch.square(torch.abs(y_true)), dim=-1))
        db_pred = 10.0 * torch.log10(self.eps + torch.mean(torch.square(torch.abs(y_pred)), dim=-1))
        loss = torch.mean(torch.abs(db_pred - db_true))

        return loss

class L1SNRLoss(_Loss):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = torch.tensor(eps)

    def forward(self, y_pred, y_true):
        batch_size = y_pred.shape[0]

        y_pred = y_pred.reshape(batch_size, -1)
        y_true = y_true.reshape(batch_size, -1)

        l1_error = torch.mean(torch.abs(y_pred - y_true), dim=-1)
        l1_true = torch.mean(torch.abs(y_true), dim=-1)

        snr = 20.0 * torch.log10((l1_true + self.eps) / (l1_error + self.eps))

        return -torch.mean(snr)
    
class L1SNRLossIgnoreSilence(_Loss):
    def __init__(self, eps=1e-3, dbthresh=-20, dbthresh_step=20):
        super().__init__()
        self.eps = torch.tensor(eps)
        self.dbthresh = dbthresh
        self.dbthresh_step = dbthresh_step

    def forward(self, y_pred, y_true):
        batch_size = y_pred.shape[0]

        y_pred = y_pred.reshape(batch_size, -1)
        y_true = y_true.reshape(batch_size, -1)

        l1_error = torch.mean(torch.abs(y_pred - y_true), dim=-1)
        l1_true = torch.mean(torch.abs(y_true), dim=-1)

        snr = 20.0 * torch.log10((l1_true + self.eps) / (l1_error + self.eps))
        
        db = 10.0 * torch.log10(torch.mean(torch.square(y_true), dim=-1) + 1e-6)
        
        if torch.sum(db > self.dbthresh) == 0:
            if torch.sum(db > self.dbthresh - self.dbthresh_step) == 0:
                return -torch.mean(snr)
            else:
                return -torch.mean(snr[db > self.dbthresh  - self.dbthresh_step])

        return -torch.mean(snr[db > self.dbthresh])

class L1SNRDecibelMatchLoss(_Loss):
    def __init__(self, db_weight=0.1, l1snr_eps=1e-3, dbeps=1e-3):
        super().__init__()
        self.l1snr = L1SNRLoss(l1snr_eps)
        self.decibel_match = DecibelMatchLoss(dbeps)
        self.db_weight = db_weight

    def forward(self, y_pred, y_true):

        return self.l1snr(y_pred, y_true) + self.decibel_match(y_pred, y_true)

class LevelMatchingRegularizationLoss(_Loss):
    """
    Implements the overall loss J = L + sg[lambda] * R.
    L is the L1SNRLoss.
    R is the Level-Matching Regularization |L_hat - L|.
    """
    def __init__(self, 
                 lambda0: float = 0.01, 
                 DeltaLambda: float = 1.0, 
                 Lmin: float = -48.0, 
                 L1SNR_eps: float = 1e-3, 
                 dB_eps: float = 1e-10):
        super().__init__()
        self.L1SNRLoss = L1SNRLoss(eps=L1SNR_eps)
        
        self.lambda0 = lambda0
        self.DeltaLambda = DeltaLambda
        self.Lmin = torch.tensor(Lmin)
        self.dB_eps = dB_eps

    def _dBRMS(self, signal: torch.Tensor) -> torch.Tensor:
        """
        Calculates dBRMS (L or L_hat) = 20 * log10(RMS).
        RMS is calculated per sample across all non-batch dimensions.
        """
        batch_size = signal.shape
        signal = signal.reshape(batch_size, -1)
        power = torch.mean(signal.abs()**2, dim=-1)
        rms = torch.sqrt(power + self.dB_eps)
        db_factor = torch.tensor(20.0, device=signal.device)
        db_level = db_factor * torch.log10(rms + self.dB_eps)
        
        return db_level # shape (Batch,)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # Move L_min to the device of the input tensors
        Lmin_tensor = self.Lmin.to(y_true.device)
        L_scalar = self.L1SNRLoss(y_pred, y_true)

        L_true = self._dBRMS(y_true) # L
        L_pred = self._dBRMS(y_pred) # L_hat

        # 3. Calculate Level-Matching Regularization R = |L_hat - L|
        R_batch = torch.abs(L_pred - L_true)

        # 4. Calculate Adaptive Weighting Lambda (Batch vector)

        # Determine η = I_{L > max(L_hat, L_min)}
        max_L_pred_Lmin = torch.max(L_pred, Lmin_tensor) 
        eta = (L_true > max_L_pred_Lmin).float()
        denominator = L_true - Lmin_tensor
        # Add dB_eps to denominator to prevent division by zero/near-zero if L_true == L_min
        R_over_diff = R_batch / (denominator + self.dB_eps) 
        # Clamp the ratio term to [0, 1]
        clamped_term = torch.clamp(R_over_diff, 0.0, 1.0)
        lambda_term = self.lambda0 + eta * self.DeltaLambda * clamped_term

        # stop-gradient
        lambda_sg = lambda_term.detach()
        weighted_R_loss_batch = lambda_sg * R_batch

        # Mean Weighted Regularization Loss (Scalar)
        R_weighted_scalar = torch.mean(weighted_R_loss_batch)

        J_total = L_scalar + R_weighted_scalar
        return J_total