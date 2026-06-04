import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture
from clustering_utils import split_and_merge_op, pairwise_distance


class R5(nn.Module):
    def __init__(self, data_type=None, arg=None, variant="simulation"):
        super(R5, self).__init__()
        self.variant = variant
        self.tau = arg.tau
        self.tau_min = getattr(arg, 'tau_min', self.tau * 0.5)
        self.margin = getattr(arg, 'margin', 0.0)
        self.ema_m = getattr(arg, 'centroid_ema', 0.9)
        self.conf_filter_ratio = float(getattr(arg, 'conf_filter_ratio', 0.2))
        self.centroids_ema = None
        self.N = 2
        self.begin = False
        self.datatype = data_type
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        if self.variant == "hln":
            self._configure_hln(arg)
        else:
            self._configure_simulation()

    def _configure_simulation(self):
        self.weight = 1
        self.warmup = 49
        self.stage = 50
        self.arg = Arg(init_K=5, temperature=1)
        self.arg.prior_nu = 100

    def _configure_hln(self, arg):
        self.warmup = int(getattr(arg, 'cl_warmup', 49))
        self.stage = int(getattr(arg, 'cl_stage', 50))

        if self.datatype == 'SPOTS':
            self.weight = 1
            self.arg = Arg(init_K=10, temperature=2)
        elif self.datatype == 'Stereo-CITE-seq':
            self.weight = 1
            self.arg = Arg(init_K=10, temperature=2)
        elif self.datatype == '10x':
            self.weight = arg.cl_weight
            self.arg = Arg(init_K=arg.init_k, temperature=2)
        elif self.datatype == 'Spatial-epigenome-transcriptome':
            self.weight = 2
            self.arg = Arg(init_K=14, temperature=2)
        else:
            self.weight = 5
            self.arg = Arg(init_K=5, temperature=2)

    def forward(self, feat, epoch):
        if epoch > self.warmup:
            if (self.begin == False) or (epoch % self.stage == 0):
                print('updating clustring...')
                self.begin = True
                new_centroids = split_and_merge_op(feat, self.arg).to(self.device)
                if self.centroids_ema is None:
                    self.centroids_ema = new_centroids
                else:
                    self.centroids_ema = self.ema_m * self.centroids_ema + (1 - self.ema_m) * new_centroids
                self.centroids = self.centroids_ema
                dist = pairwise_distance(feat, self.centroids)
                value, pred = torch.min(dist, dim=1)
            else:
                dist = pairwise_distance(feat, self.centroids)
                value, pred = torch.min(dist, dim=1)

            sample_weight = self._confidence_weight(dist)
            cl_loss = self.CL(feat, pred, self.centroids, self._tau(epoch), sample_weight=sample_weight)
        else:
            cl_loss = 0

        ramp = min(1.0, max(0.0, float(epoch - self.warmup) / max(1.0, float(self.stage))))
        return cl_loss * self.weight * ramp

    def get_pred(self, x, class_num):
        gmm = GaussianMixture(n_components=class_num, random_state=0)
        gmm.fit(x)
        labels = gmm.predict(x)
        return labels

    def CL(self, feat, pred, centers, tau_eff, sample_weight=None):
        feat = F.normalize(feat.float(), p=2, dim=1)
        centers = F.normalize(centers.float(), p=2, dim=1)
        logits = torch.matmul(feat, centers.t()) / tau_eff
        if self.margin > 0:
            logits[torch.arange(logits.size(0), device=logits.device), pred] -= self.margin
        loss = F.cross_entropy(logits, pred, reduction='none')
        if sample_weight is not None:
            loss = loss * sample_weight
        return loss.mean()

    def _confidence_weight(self, dist):
        if dist.ndim != 2 or dist.shape[0] == 0:
            return None
        if dist.shape[1] < 2:
            return torch.ones(dist.shape[0], device=dist.device, dtype=dist.dtype)

        with torch.no_grad():
            top2 = torch.topk(dist, k=2, largest=False).values
            margin = top2[:, 1] - top2[:, 0]
            std = margin.std(unbiased=False)
            if std <= 1e-12:
                weight = torch.ones_like(margin)
            else:
                weight = torch.sigmoid((margin - margin.mean()) / (std + 1e-12))

            if self.conf_filter_ratio > 0:
                q = min(max(self.conf_filter_ratio, 0.0), 0.99)
                thr = torch.quantile(margin, q)
                weight = weight * (margin >= thr).float()

            mean_w = weight.mean()
            if mean_w <= 1e-12:
                return torch.ones_like(weight)
            return (weight / mean_w).detach()

    def _tau(self, epoch):
        if self.tau_min <= 0 or self.tau_min >= self.tau:
            return self.tau

        if self.variant == "hln":
            progress = max(0.0, (epoch - 50) / 200.0)
        else:
            progress = max(0.0, (epoch - self.warmup) / max(1.0, self.stage * 2))

        progress = min(progress, 1.0)
        return self.tau - (self.tau - self.tau_min) * progress


class R5_HLN(R5):
    def __init__(self, data_type=None, arg=None):
        super(R5_HLN, self).__init__(data_type=data_type, arg=arg, variant="hln")


class Arg:
    def __init__(self, init_K, temperature=1):
        self.pi_prior = 'uniform'
        self.prior_dir_counts = 0.1
        self.prior_mu_0 = 'data_mean'
        self.prior_sigma_choice = 'isotropic'
        self.prior_sigma_scale = .005
        self.prior_kappa = 0.0001
        self.prior_nu = init_K * 3
        self.class_num = init_K
        self.temperature = temperature


class uniform_loss(nn.Module):
    def __init__(self, t=0.07):
        super(uniform_loss, self).__init__()
        self.t = t

    def forward(self, x):
        return x.matmul(x.T).div(self.t).exp().sum(dim=-1).log().mean()
