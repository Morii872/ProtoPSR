import torch
import time
import copy
import numpy as np
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler
from tqdm import tqdm
from clustering_utils import pairwise_distance
from .model import Encoder_overall
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from .preprocess import adjacent_matrix_preprocessing
from .optimal_clustering import R5 as R5_3M, R5_HLN as R5_2M
from .train_utils import Parametered_Graph

class Train:
    def __init__(self, 
        data,
        datatype,
        device,
        random_seed = 2024,
        dim_input=3000,
        dim_output=64,
        Arg=None
        ):

        self.data = data.copy()
        self.datatype = datatype
        self.device = device
        self.random_seed = random_seed
        self.dim_input = dim_input
        self.dim_output = dim_output
        
        # adj
        self.adata_omics1 = self.data['adata_omics1']
        self.adata_omics2 = self.data['adata_omics2']
        self.adj = adjacent_matrix_preprocessing(self.adata_omics1, self.adata_omics2)
        self.adj_spatial_omics1 = self.adj['adj_spatial_omics1'].to_dense().to(self.device)
        self.adj_spatial_omics2 = self.adj['adj_spatial_omics2'].to_dense().to(self.device)
        self.adj_feature_omics1 = self.adj['adj_feature_omics1'].to_dense().to(self.device)
        self.adj_feature_omics2 = self.adj['adj_feature_omics2'].to_dense().to(self.device)

        self.paramed_adj_omics1 = Parametered_Graph(self.adj_feature_omics1, self.device).to(self.device)
        self.paramed_adj_omics2 = Parametered_Graph(self.adj_feature_omics2, self.device).to(self.device)

        self.adj_feature_omics1_copy = copy.deepcopy(self.adj_feature_omics1)
        self.adj_feature_omics2_copy = copy.deepcopy(self.adj_feature_omics2)

        self.EMA_coeffi = 0.9
        self.K = 5
        self.T = 4
        self.arg = Arg
        self.lambda_psr = getattr(Arg, 'lambda_psr', 0.0)
        self.psr_warmup = getattr(Arg, 'psr_warmup', 100)

        self.clustering = R5_2M(self.datatype, self.arg)

        self._prev_pseudo = None
        self.pseudo_stability = []
        self._pre_psr_embedding = None
        self._pre_psr_epoch = None
        
        # feature
        self.features_omics1 = torch.FloatTensor(self.adata_omics1.obsm['feat'].copy()).to(self.device)
        self.features_omics2 = torch.FloatTensor(self.adata_omics2.obsm['feat'].copy()).to(self.device)
        
        self.n_cell_omics1 = self.adata_omics1.n_obs
        self.n_cell_omics2 = self.adata_omics2.n_obs
        
        # dimension of input feature
        self.dim_input1 = self.features_omics1.shape[1]
        self.dim_input2 = self.features_omics2.shape[1]
        self.dim_output1 = self.dim_output
        self.dim_output2 = self.dim_output
        
        if self.datatype == 'SPOTS':
           self.epochs = 200
           self.weight_factors = [Arg.RNA_weight, Arg.ADT_weight]
           self.weight_decay = 5e-3
           self.learning_rate = 0.01
           
        elif self.datatype == 'Stereo-CITE-seq':
           self.epochs = 300
           self.weight_factors = [Arg.RNA_weight, Arg.ADT_weight]
           self.weight_decay = 5e-2
           self.learning_rate = 0.01
           
        elif self.datatype == '10x':
           self.learning_rate = 0.005
           self.epochs = 300
           self.weight_factors = [Arg.RNA_weight, Arg.ADT_weight]
           self.weight_decay = 5e-3
           self.EMA_coeffi = Arg.alpha
            
        elif self.datatype == 'Spatial-epigenome-transcriptome': 
           self.epochs = 300
           self.weight_factors = [Arg.RNA_weight, Arg.ADT_weight]
           self.learning_rate = 0.001
           self.weight_decay = 5e-3
    
    def train(self):

        self.model = Encoder_overall(self.dim_input1, self.dim_output1, self.dim_input2, self.dim_output2).to(self.device)
        self.optimizer = torch.optim.SGD(list(self.model.parameters()) +
                                          list(self.paramed_adj_omics1.parameters()) +
                                          list(self.paramed_adj_omics2.parameters()),
                                          lr=self.learning_rate,
                                          momentum=0.9,
                                          weight_decay=self.weight_decay)
        scheduler = lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs)

        self.model.train()
        from torch.cuda.amp import GradScaler, autocast
        for epoch in tqdm(range(self.epochs)):
            scaler = torch.cuda.amp.GradScaler()
            with autocast():
                self.model.train()

                results = self.model(self.features_omics1, self.features_omics2, self.adj_spatial_omics1, self.adj_feature_omics1, self.adj_spatial_omics2, self.adj_feature_omics2)

                # Snapshot a pre-PSR embedding for mechanism plots (before PSR is activated).
                snapshot_epoch = int(min(self.psr_warmup, self.epochs - 1))
                if self.lambda_psr > 0 and epoch == snapshot_epoch and self._pre_psr_embedding is None:
                    with torch.no_grad():
                        self._pre_psr_embedding = (
                            F.normalize(results['emb_latent_combined'].detach().float(), p=2, eps=1e-12, dim=1)
                            .cpu()
                            .numpy()
                        )
                        self._pre_psr_epoch = int(epoch)

                # reconstruction loss
                self.loss_recon_omics1 = F.mse_loss(self.features_omics1, results['emb_recon_omics1'])
                self.loss_recon_omics2 = F.mse_loss(self.features_omics2, results['emb_recon_omics2'])

                loss_recon = self.weight_factors[0]*self.loss_recon_omics1 + self.weight_factors[1]*self.loss_recon_omics2

                updated_adj_omics1 = self.paramed_adj_omics1()
                updated_adj_omics2 = self.paramed_adj_omics2()

                loss_fro = (torch.norm(updated_adj_omics1 - self.adj_feature_omics1_copy.detach(), p='fro') +
                            torch.norm(updated_adj_omics2 - self.adj_feature_omics2_copy.detach(), p='fro'))/2

                clustering_loss = self.clustering(results['emb_latent_combined'], epoch)
                psr_loss = self._psr_loss(results['emb_latent_combined'], epoch)

                # print(loss, loss_fro, clustering_loss, psr_loss)

                loss = loss_recon + clustering_loss + loss_fro + self.lambda_psr * psr_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            # scheduler.step()

            # Track pseudo-label stability between consecutive epochs (after prototypes are available).
            if getattr(self.clustering, 'begin', False) and hasattr(self.clustering, 'centroids'):
                with torch.no_grad():
                    emb = results['emb_latent_combined'].detach().float()
                    dist = pairwise_distance(emb, self.clustering.centroids)
                    pred = torch.argmin(dist, dim=1).detach().cpu().numpy().astype(int)

                if self._prev_pseudo is not None and pred.shape[0] == self._prev_pseudo.shape[0]:
                    nmi = float(normalized_mutual_info_score(self._prev_pseudo, pred))
                    ari = float(adjusted_rand_score(self._prev_pseudo, pred))
                    changed_ratio = float((pred != self._prev_pseudo).mean())
                    k = int(np.unique(pred).size)
                    self.pseudo_stability.append(
                        {
                            "epoch": int(epoch),
                            "NMI": nmi,
                            "ARI": ari,
                            "changed_ratio": changed_ratio,
                            "K": k,
                        }
                    )

                self._prev_pseudo = pred

            print(f"epoch {epoch}: total {loss:.4f} | recon {loss_recon:.4f} | clustering {clustering_loss:.4f} | psr {psr_loss:.4f} | adj {loss_fro:.4f}")


            self.adj_feature_omics1 = self.paramed_adj_omics1()
            self.adj_feature_omics2 = self.paramed_adj_omics2()

            self.adj_feature_omics1_copy = self.EMA_coeffi * self.adj_feature_omics1_copy + (
                    1 - self.EMA_coeffi) * self.adj_feature_omics1.detach().clone()
            self.adj_feature_omics2_copy = self.EMA_coeffi * self.adj_feature_omics2_copy + (
                    1 - self.EMA_coeffi) * self.adj_feature_omics2.detach().clone()

        print("Model training finished!\n")

        start_time = time.time()
    
        with torch.no_grad():
          self.model.eval()
          results = self.model(self.features_omics1, self.features_omics2, self.adj_spatial_omics1, self.adj_feature_omics1, self.adj_spatial_omics2, self.adj_feature_omics2)

        end_time = time.time()
        print("Infer time: ", end_time - start_time)

        emb_omics1 = F.normalize(results['emb_latent_omics1'], p=2, eps=1e-12, dim=1)  
        emb_omics2 = F.normalize(results['emb_latent_omics2'], p=2, eps=1e-12, dim=1)
        emb_combined = F.normalize(results['emb_latent_combined'], p=2, eps=1e-12, dim=1)

        A_no_diag = self.paramed_adj_omics2().cpu().detach().clone()
        A_no_diag.fill_diagonal_(0)
        
        output = {'emb_latent_omics1': emb_omics1.detach().cpu().numpy(),
                  'emb_latent_omics2': emb_omics2.detach().cpu().numpy(),
                  'ProtoPSR': emb_combined.detach().cpu().numpy(),
                  'adj_feature_omics1': self.adj_feature_omics1.detach().cpu().numpy(),
                  'pseudo_stability': self.pseudo_stability,
        }
        if self._pre_psr_embedding is not None:
            output['ProtoPSR_pre_psr'] = self._pre_psr_embedding
            output['pre_psr_epoch'] = self._pre_psr_epoch
        
        return output

    def _psr_loss(self, emb, epoch):
        if (epoch <= self.psr_warmup) or (not getattr(self.clustering, 'begin', False)):
            return torch.tensor(0., device=self.device)

        with torch.no_grad():
            dist = pairwise_distance(emb, self.clustering.centroids)
            pred = torch.argmin(dist, dim=1)
            same = (pred[:, None] == pred[None, :]).float()

        emb_norm = F.normalize(emb, p=2, eps=1e-12, dim=1)
        sim = torch.matmul(emb_norm, emb_norm.t())
        sim = (sim + 1) / 2
        mask = ~torch.eye(sim.shape[0], device=sim.device).bool()

        return F.mse_loss(sim[mask], same[mask])


class Train_3M:
    def __init__(self,
                 data,
                 datatype='Triplet',
                 device=torch.device('cpu'),
                 random_seed=2024,
                 learning_rate=0.0005,
                 weight_decay=2e-2,
                 epochs=200,
                 dim_input=3000,
                 dim_output=128,
                 weight_factors=[1, 1, 1],
                 Arg=None
                 ):
        self.arg = Arg
        self.data = data.copy()
        self.datatype = datatype
        self.device = device
        self.random_seed = random_seed
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.dim_input = dim_input
        self.dim_output = dim_output
        self.weight_factors = weight_factors
        self.lambda_psr = getattr(Arg, 'lambda_psr', 0.0)
        self.psr_warmup = getattr(Arg, 'psr_warmup', 100)

        self.adata_omics1 = self.data['adata_omics1']
        self.adata_omics2 = self.data['adata_omics2']
        self.adata_omics3 = self.data['adata_omics3']
        self.adj = adjacent_matrix_preprocessing(self.adata_omics1, self.adata_omics2, self.adata_omics3)
        self.adj_spatial_omics1 = self.adj['adj_spatial_omics1'].to(self.device).to_dense()
        self.adj_spatial_omics2 = self.adj['adj_spatial_omics2'].to(self.device).to_dense()
        self.adj_spatial_omics3 = self.adj['adj_spatial_omics3'].to(self.device).to_dense()
        self.adj_feature_omics1 = self.adj['adj_feature_omics1'].to(self.device).to_dense()
        self.adj_feature_omics2 = self.adj['adj_feature_omics2'].to(self.device).to_dense()
        self.adj_feature_omics3 = self.adj['adj_feature_omics3'].to(self.device).to_dense()

        self.adj_feature_omics1_copy = copy.deepcopy(self.adj_feature_omics1)
        self.adj_feature_omics2_copy = copy.deepcopy(self.adj_feature_omics2)
        self.adj_feature_omics3_copy = copy.deepcopy(self.adj_feature_omics3)

        self.paramed_adj_omics1 = Parametered_Graph(self.adj_feature_omics1, self.device).to(self.device)
        self.paramed_adj_omics2 = Parametered_Graph(self.adj_feature_omics2, self.device).to(self.device)
        self.paramed_adj_omics3 = Parametered_Graph(self.adj_feature_omics3, self.device).to(self.device)

        self.clustering = R5_3M(self.datatype, self.arg)
        self.EMA_coeffi = 0.9

        self._prev_pseudo = None
        self.pseudo_stability = []
        self._pre_psr_embedding = None
        self._pre_psr_epoch = None

        self.features_omics1 = torch.FloatTensor(self.adata_omics1.obsm['feat'].copy()).to(self.device)
        self.features_omics2 = torch.FloatTensor(self.adata_omics2.obsm['feat'].copy()).to(self.device)
        self.features_omics3 = torch.FloatTensor(self.adata_omics3.obsm['feat'].copy()).to(self.device)

        self.dim_input1 = self.features_omics1.shape[1]
        self.dim_input2 = self.features_omics2.shape[1]
        self.dim_input3 = self.features_omics3.shape[1]
        self.dim_output1 = self.dim_output
        self.dim_output2 = self.dim_output
        self.dim_output3 = self.dim_output

    def train(self):
        self.model = Encoder_overall(self.dim_input1, self.dim_output1, self.dim_input2, self.dim_output2,
                                     self.dim_input3, self.dim_output3).to(self.device)
        self.optimizer = torch.optim.SGD(list(self.model.parameters()) +
                                         list(self.paramed_adj_omics1.parameters()) +
                                         list(self.paramed_adj_omics2.parameters()) +
                                         list(self.paramed_adj_omics3.parameters()),
                                         lr=self.learning_rate,
                                         momentum=0.9,
                                         weight_decay=self.weight_decay
                                         )

        self.model.train()
        for epoch in tqdm(range(self.epochs)):
            self.model.train()
            results = self.model(self.features_omics1, self.features_omics2, self.features_omics3,
                                 self.adj_spatial_omics1, self.adj_feature_omics1,
                                 self.adj_spatial_omics2, self.adj_feature_omics2,
                                 self.adj_spatial_omics3, self.adj_feature_omics3)

            snapshot_epoch = int(min(self.psr_warmup, self.epochs - 1))
            if self.lambda_psr > 0 and epoch == snapshot_epoch and self._pre_psr_embedding is None:
                with torch.no_grad():
                    self._pre_psr_embedding = (
                        F.normalize(results['emb_latent_combined'].detach().float(), p=2, eps=1e-12, dim=1)
                        .cpu()
                        .numpy()
                    )
                    self._pre_psr_epoch = int(epoch)

            self.loss_recon_omics1 = F.mse_loss(self.features_omics1, results['emb_recon_omics1'])
            self.loss_recon_omics2 = F.mse_loss(self.features_omics2, results['emb_recon_omics2'])
            self.loss_recon_omics3 = F.mse_loss(self.features_omics3, results['emb_recon_omics3'])

            recon_loss = (self.weight_factors[0] * self.loss_recon_omics1 +
                          self.weight_factors[1] * self.loss_recon_omics2 +
                          self.weight_factors[2] * self.loss_recon_omics3)

            dpcl_loss = self.clustering(results['emb_latent_combined'], epoch)
            psr_loss = self._psr_loss(results['emb_latent_combined'], epoch)

            updated_adj_omics1 = self.paramed_adj_omics1.normalize()
            updated_adj_omics2 = self.paramed_adj_omics2.normalize()
            updated_adj_omics3 = self.paramed_adj_omics3.normalize()

            loss_adj = (torch.norm(updated_adj_omics1 - self.adj_feature_omics1_copy.detach(), p='fro') +
                        torch.norm(updated_adj_omics2 - self.adj_feature_omics2_copy.detach(), p='fro') +
                        torch.norm(updated_adj_omics3 - self.adj_feature_omics3_copy.detach(), p='fro')) / 3

            loss = recon_loss + dpcl_loss + loss_adj + self.lambda_psr * psr_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            if getattr(self.clustering, 'begin', False) and hasattr(self.clustering, 'centroids'):
                with torch.no_grad():
                    emb = results['emb_latent_combined'].detach().float()
                    dist = pairwise_distance(emb, self.clustering.centroids)
                    pred = torch.argmin(dist, dim=1).detach().cpu().numpy().astype(int)

                if self._prev_pseudo is not None and pred.shape[0] == self._prev_pseudo.shape[0]:
                    nmi = float(normalized_mutual_info_score(self._prev_pseudo, pred))
                    ari = float(adjusted_rand_score(self._prev_pseudo, pred))
                    changed_ratio = float((pred != self._prev_pseudo).mean())
                    k = int(np.unique(pred).size)
                    self.pseudo_stability.append(
                        {
                            "epoch": int(epoch),
                            "NMI": nmi,
                            "ARI": ari,
                            "changed_ratio": changed_ratio,
                            "K": k,
                        }
                    )

                self._prev_pseudo = pred

            print(f"epoch {epoch}: total {loss:.4f} | recon {recon_loss:.4f} | dpcl {dpcl_loss:.4f} | psr {psr_loss:.4f} | adj {loss_adj:.4f}")

            self.adj_feature_omics1 = self.paramed_adj_omics1()
            self.adj_feature_omics2 = self.paramed_adj_omics2()
            self.adj_feature_omics3 = self.paramed_adj_omics3()

            self.adj_feature_omics1_copy = self.EMA_coeffi * self.adj_feature_omics1_copy + (
                    1 - self.EMA_coeffi) * updated_adj_omics1.detach().clone()
            self.adj_feature_omics2_copy = self.EMA_coeffi * self.adj_feature_omics2_copy + (
                    1 - self.EMA_coeffi) * updated_adj_omics2.detach().clone()
            self.adj_feature_omics3_copy = self.EMA_coeffi * self.adj_feature_omics3_copy + (
                    1 - self.EMA_coeffi) * updated_adj_omics3.detach().clone()

        print("Model training finished!\n")

        with torch.no_grad():
            self.model.eval()
            results = self.model(self.features_omics1, self.features_omics2, self.features_omics3,
                                 self.adj_spatial_omics1, self.adj_feature_omics1,
                                 self.adj_spatial_omics2, self.adj_feature_omics2,
                                 self.adj_spatial_omics3, self.adj_feature_omics3
                                 )

        emb_omics1 = F.normalize(results['emb_latent_omics1'], p=2, eps=1e-12, dim=1)
        emb_omics2 = F.normalize(results['emb_latent_omics2'], p=2, eps=1e-12, dim=1)
        emb_omics3 = F.normalize(results['emb_latent_omics3'], p=2, eps=1e-12, dim=1)
        emb_combined = F.normalize(results['emb_latent_combined'], p=2, eps=1e-12, dim=1)

        output = {'emb_latent_omics1': emb_omics1.detach().cpu().numpy(),
                  'emb_latent_omics2': emb_omics2.detach().cpu().numpy(),
                  'emb_latent_omics3': emb_omics3.detach().cpu().numpy(),
                  'ProtoPSR': emb_combined.detach().cpu().numpy(),
                  'pseudo_stability': self.pseudo_stability,
                  }
        if self._pre_psr_embedding is not None:
            output['ProtoPSR_pre_psr'] = self._pre_psr_embedding
            output['pre_psr_epoch'] = self._pre_psr_epoch

        return output

    def _psr_loss(self, emb, epoch):
        if (epoch <= self.psr_warmup) or (not getattr(self.clustering, 'begin', False)):
            return torch.tensor(0., device=self.device)

        with torch.no_grad():
            dist = pairwise_distance(emb, self.clustering.centroids)
            pred = torch.argmin(dist, dim=1)
            same = (pred[:, None] == pred[None, :]).float()

        emb_norm = F.normalize(emb, p=2, eps=1e-12, dim=1)
        sim = torch.matmul(emb_norm, emb_norm.t())
        sim = (sim + 1) / 2
        mask = ~torch.eye(sim.shape[0], device=sim.device).bool()

        return F.mse_loss(sim[mask], same[mask])
