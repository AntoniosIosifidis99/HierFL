# The structure of the client
# Should include following funcitons
# 1. Client intialization, dataloaders, model(include optimizer)
# 2. Client model update
# 3. Client send updates to server
# 4. Client receives updates from server
# 5. Client modify local model based on the feedback from the server
from torch.autograd import Variable
import torch
import torch.nn.functional as F
from models.initialize_model import initialize_model
import copy
import numpy as np
from sklearn.mixture import GaussianMixture

class Client():

    def __init__(self, id, train_loader, test_loader, args, device):
        self.id = id
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.model = initialize_model(args, device)
        # copy.deepcopy(self.model.shared_layers.state_dict())
        self.receiver_buffer = {}
        self.batch_size = args.batch_size
        #record local update epoch
        self.epoch = 0
        # record the time
        self.clock = []
        # store fitted GMM statistics
        self.gmm_stats = None
        self.args = args
        self.device = device
        self.local_label_set = None
        self.global_atlas = None
        self.missing_classes = []

    def local_update(self, num_iter, device):
        itered_num = 0
        loss = 0.0
        end = False
        # the upperbound selected in the following is because it is expected that one local update will never reach 1000
        for epoch in range(1000):
            for data in self.train_loader:
                inputs, labels = data
                inputs = Variable(inputs).to(device)
                labels = Variable(labels).to(device)
                loss += self.model.optimize_model(input_batch=inputs,
                                                  label_batch=labels)
                itered_num += 1
                if itered_num >= num_iter:
                    end = True
                    # print(f"Iterer number {itered_num}")
                    self.epoch += 1
                    self.model.exp_lr_sheduler(epoch=self.epoch)
                    # self.model.print_current_lr()
                    break
            if end: break
            self.epoch += 1
            self.model.exp_lr_sheduler(epoch = self.epoch)
            # self.model.print_current_lr()
        # print(itered_num)
        # print(f'The {self.epoch}')
        loss /= num_iter
        return loss

    def _extract_feature_batch(self, inputs):
        """Extract intermediate embeddings from the shared model.

        For ResNet backbones we tap features before the classification head.
        For other models, we flatten the model output to produce a feature
        vector per sample.
        """
        shared_layers = self.model.shared_layers
        if hasattr(shared_layers, 'layer4') and hasattr(shared_layers, 'linear'):
            # Mirror the forward pass but stop before the final linear layer.
            out = F.relu(shared_layers.bn1(shared_layers.conv1(inputs)))
            out = shared_layers.layer1(out)
            out = shared_layers.layer2(out)
            out = shared_layers.layer3(out)
            out = shared_layers.layer4(out)
            out = F.avg_pool2d(out, 4)
            out = torch.flatten(out, 1)
            return out
        # Fallback: treat model output as the feature
        outputs = shared_layers(inputs)
        return torch.flatten(outputs, 1)

    def extract_embeddings(self, max_batches=None):
        """Run the shared model to collect feature embeddings and labels.

        Args:
            max_batches: optional cap on batches to process to limit cost.

        Returns:
            features (np.ndarray), labels (np.ndarray)
        """
        self.model.shared_layers.train(False)
        feature_list = []
        label_list = []
        with torch.no_grad():
            for batch_idx, (inputs, labels) in enumerate(self.train_loader):
                inputs = inputs.to(self.device)
                embeddings = self._extract_feature_batch(inputs)
                feature_list.append(embeddings.cpu())
                label_list.append(labels)
                if max_batches is not None and (batch_idx + 1) >= max_batches:
                    break
        self.model.shared_layers.train(True)
        if not feature_list:
            return np.empty((0,)), np.empty((0,))
        features = torch.cat(feature_list, dim=0).numpy()
        labels = torch.cat(label_list, dim=0).numpy()
        return features, labels

    def fit_local_gmm(self, max_batches=None):
        """Fit a Gaussian Mixture Model on local embeddings.

        The fitted statistics (means, covariances, weights) are cached in
        ``self.gmm_stats`` and returned for serialization.
        """
        features, labels = self.extract_embeddings(max_batches=max_batches)
        if features.size == 0:
            self.gmm_stats = None
            return None
        gmm = GaussianMixture(
            n_components=self.args.gmm_components,
            covariance_type='full',
            random_state=self.args.seed,
        )
        gmm.fit(features)
        unique_classes = np.unique(labels).tolist()
        self.gmm_stats = {
            'client_id': self.id,
            'n_components': gmm.n_components,
            'weights': gmm.weights_.tolist(),
            'means': gmm.means_.tolist(),
            'covariances': gmm.covariances_.tolist(),
            'converged': bool(gmm.converged_),
            'classes_seen': unique_classes,
        }
        return self.gmm_stats

    def send_gmm_to_edgeserver(self, edgeserver, max_batches=None):
        """Fit a local GMM and send the serialized statistics to the edge."""
        gmm_payload = self.fit_local_gmm(max_batches=max_batches)
        edgeserver.receive_client_gmm(client_id=self.id, gmm_stats=gmm_payload)
        return gmm_payload

    def compute_local_label_set(self):
        """Collect the unique labels present in the local training data."""
        if self.local_label_set is not None:
            return self.local_label_set
        label_set = set()
        for _, labels in self.train_loader:
            label_set.update(labels.numpy().tolist())
        self.local_label_set = sorted(label_set)
        return self.local_label_set

    def detect_missing_classes(self, global_atlas):
        """Compare local labels against the Global Atlas to find coverage gaps."""
        if not global_atlas:
            self.missing_classes = []
            return self.missing_classes
        global_classes = set(global_atlas.get('classes_covered', []))
        local_classes = set(self.compute_local_label_set())
        self.missing_classes = sorted(list(global_classes - local_classes))
        return self.missing_classes

    def receive_global_atlas(self, global_atlas):
        """Store the Global Atlas and derive the list of missing classes."""
        self.global_atlas = global_atlas
        return self.detect_missing_classes(global_atlas)

    def test_model(self, device):
        correct = 0.0
        total = 0.0
        with torch.no_grad():
            for data in self.test_loader:
                inputs, labels = data
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = self.model.test_model(input_batch= inputs)
                _, predict = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predict == labels).sum().item()
        return correct, total

    def send_to_edgeserver(self, edgeserver, include_gmm=False, max_batches=None):
        edgeserver.receive_from_client(client_id= self.id,
                                        cshared_state_dict = copy.deepcopy(self.model.shared_layers.state_dict())
                                        )
        if include_gmm:
            self.send_gmm_to_edgeserver(edgeserver, max_batches=max_batches)
        return None

    def receive_from_edgeserver(self, shared_state_dict):
        self.receiver_buffer = shared_state_dict
        return None

    def sync_with_edgeserver(self):
        """
        The global has already been stored in the buffer
        :return: None
        """
        # self.model.shared_layers.load_state_dict(self.receiver_buffer)
        self.model.update_model(self.receiver_buffer)
        return None

