# The structure of the edge server
# THe edge should include following funcitons
# 1. Server initialization
# 2. Server receives updates from the client
# 3. Server sends the aggregated information back to clients
# 4. Server sends the updates to the cloud server
# 5. Server receives the aggregated information from the cloud server

import copy
from average import average_weights

class Edge():

    def __init__(self, id, cids, shared_layers):
        """
        id: edge id
        cids: ids of the clients under this edge
        receiver_buffer: buffer for the received updates from selected clients
        shared_state_dict: state dict for shared network
        id_registration: participated clients in this round of traning
        sample_registration: number of samples of the participated clients in this round of training
        all_trainsample_num: the training samples for all the clients under this edge
        shared_state_dict: the dictionary of the shared state dict
        clock: record the time after each aggregation
        :param id: Index of the edge
        :param cids: Indexes of all the clients under this edge
        :param shared_layers: Structure of the shared layers
        :return:
        """
        self.id = id
        self.cids = cids
        self.receiver_buffer = {}
        self.shared_state_dict = {}
        self.id_registration = []
        self.sample_registration = {}
        self.all_trainsample_num = 0
        self.shared_state_dict = shared_layers.state_dict()
        self.clock = []
        self.gmm_buffer = {}
        self.local_atlas = None
        self.global_atlas = None

    def refresh_edgeserver(self):
        self.receiver_buffer.clear()
        del self.id_registration[:]
        self.sample_registration.clear()
        self.gmm_buffer.clear()
        self.local_atlas = None
        self.global_atlas = None
        return None

    def client_register(self, client):
        self.id_registration.append(client.id)
        self.sample_registration[client.id] = len(client.train_loader.dataset)
        return None

    def receive_from_client(self, client_id, cshared_state_dict):
        self.receiver_buffer[client_id] = cshared_state_dict
        return None

    def receive_client_gmm(self, client_id, gmm_stats):
        self.gmm_buffer[client_id] = gmm_stats
        return None

    def build_local_atlas(self):
        """Aggregate received client GMMs into a Local Atlas.

        The atlas is a dictionary capturing the contributing clients and their
        serialized mixture statistics. It also records the unique classes
        observed across participating clients to help downstream knowledge
        tracking at the cloud.
        """
        atlas_entries = [stats for stats in self.gmm_buffer.values() if stats]
        classes_covered = set()
        for stats in atlas_entries:
            classes_covered.update(stats.get('classes_seen', []))
        self.local_atlas = {
            'edge_id': self.id,
            'num_clients': len(atlas_entries),
            'classes_covered': sorted(classes_covered),
            'client_gmms': atlas_entries,
        }
        return self.local_atlas

    def aggregate(self, args):
        """
        Using the old aggregation funciton
        :param args:
        :return:
        """
        received_dict = [dict for dict in self.receiver_buffer.values()]
        sample_num = [snum for snum in self.sample_registration.values()]
        self.shared_state_dict = average_weights(w = received_dict,
                                                 s_num= sample_num)

    def send_to_client(self, client):
        client.receive_from_edgeserver(copy.deepcopy(self.shared_state_dict))
        return None

    def send_to_cloudserver(self, cloud):
        cloud.receive_from_edge(edge_id=self.id,
                                eshared_state_dict= copy.deepcopy(
                                    self.shared_state_dict))
        return None

    def send_atlas_to_cloudserver(self, cloud):
        """Transmit the Local Atlas to the cloud server.

        The atlas is (re)built to ensure it reflects the latest buffered client
        statistics before being forwarded.
        """
        if self.local_atlas is None:
            self.build_local_atlas()
        cloud.receive_edge_atlas(edge_id=self.id,
                                 atlas=copy.deepcopy(self.local_atlas))
        return None

    def receive_from_cloudserver(self, shared_state_dict):
        self.shared_state_dict = shared_state_dict
        return None

    def receive_global_atlas(self, global_atlas):
        self.global_atlas = global_atlas
        return None

    def broadcast_global_atlas(self, clients):
        """Push the Global Atlas down to all clients under this edge."""
        if not self.global_atlas:
            return None
        for cid in self.cids:
            clients[cid].receive_global_atlas(copy.deepcopy(self.global_atlas))
        return None

