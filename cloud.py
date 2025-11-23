# The structure of the server
# The server should include the following functions:
# 1. Server initialization
# 2. Server reveives updates from the user
# 3. Server send the aggregated information back to clients
import copy
from average import average_weights

class Cloud():

    def __init__(self, shared_layers):
        self.receiver_buffer = {}
        self.shared_state_dict = {}
        self.id_registration = []
        self.sample_registration = {}
        # self.shared_state_dict = shared_layers.state_dict()
        self.clock = []
        self.atlas_buffer = {}
        self.global_atlas = None

    def refresh_cloudserver(self):
        self.receiver_buffer.clear()
        del self.id_registration[:]
        self.sample_registration.clear()
        self.atlas_buffer.clear()
        self.global_atlas = None
        return None

    def edge_register(self, edge):
        self.id_registration.append(edge.id)
        self.sample_registration[edge.id] = edge.all_trainsample_num
        return None

    def receive_from_edge(self, edge_id, eshared_state_dict):
        self.receiver_buffer[edge_id] = eshared_state_dict
        return None

    def receive_edge_atlas(self, edge_id, atlas):
        self.atlas_buffer[edge_id] = atlas
        return None

    def build_global_atlas(self):
        """Merge Local Atlases from edges into a Global Statistical Atlas."""
        atlas_entries = [atlas for atlas in self.atlas_buffer.values() if atlas]
        classes_covered = set()
        client_gmms = []
        edge_ids = []
        num_clients = 0
        for atlas in atlas_entries:
            classes_covered.update(atlas.get('classes_covered', []))
            client_gmms.extend(atlas.get('client_gmms', []))
            num_clients += atlas.get('num_clients', 0)
            edge_id = atlas.get('edge_id')
            if edge_id is not None:
                edge_ids.append(edge_id)

        self.global_atlas = {
            'num_edges': len(atlas_entries),
            'edge_ids': sorted(edge_ids),
            'num_clients': num_clients,
            'classes_covered': sorted(classes_covered),
            'client_gmms': client_gmms,
        }
        return self.global_atlas

    def aggregate(self, args):
        received_dict = [dict for dict in self.receiver_buffer.values()]
        sample_num = [snum for snum in self.sample_registration.values()]
        self.shared_state_dict = average_weights(w=received_dict,
                                                 s_num=sample_num)
        return None

    def send_to_edge(self, edge):
        edge.receive_from_cloudserver(copy.deepcopy(self.shared_state_dict))
        return None

    def send_global_atlas(self, edge):
        if self.global_atlas is None:
            self.build_global_atlas()
        edge.receive_global_atlas(copy.deepcopy(self.global_atlas))
        return None

