import numpy as np

def select_random_action(actions_array):
    if len(actions_array) == 0:
        return None
    
    random_idx = np.random.randint(0, len(actions_array))
    return actions_array[random_idx]

