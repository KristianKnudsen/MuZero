import numpy as np

class Mnode:
    def __init__(self, state, parent=None, action=None, children=[], visits=0, value=0):
        self.state = state
        self.parent = parent
        self.children = children
        # Number of visits to this node.
        self.visits = visits
        # Reward utility so far.
        self.value = value
        # Action that got us to this node
        self.action = action
    
    @staticmethod
    def ucb(node, c_param=1.4):
        if node.visits == 0:
            return np.inf
        return node.value / node.visits + c_param * np.sqrt(np.log(node.parent.visits) / node.visits)
    
    @staticmethod
    def ucb_get_child(children, ucb_function=None):
        """Return the child with the highest UCB value from a collection of children"""
        if ucb_function is None:
            ucb_function = Mnode.ucb
        return max(children, key=ucb_function)
    
    @staticmethod
    def add_child(node, child_state, action):
        # Create a new node without modifying existing state
        child = Mnode(child_state, node, action)
        # Create a new node with updated children list
        new_node = Mnode(
            state=node.state,
            parent=node.parent,
            action=node.action,
            children=node.children + [child],
            visits=node.visits,
            value=node.value
        )
        return new_node
    
    @staticmethod
    def update(node, reward):
        # Return a new node rather than modifying in place
        return Mnode(
            state=node.state,
            parent=node.parent,
            action=node.action,
            children=node.children.copy(),
            visits=node.visits + 1,
            value=node.value + reward
        )
    
    def __str__(self):
        # Start with basic node information
        result = f"Mnode(state={self.state}, action={self.action}, visits={self.visits}, value={self.value})"
        
        # Add UCB summary of children without recursing deeply
        if self.children:
            children_ucbs = [f"{i}:{Mnode.udb(child):.3f}" for i, child in enumerate(self.children)]
            children_summary = f", children_ucbs=[{', '.join(children_ucbs)}]"
            result = result[:-1] + children_summary + ")"
        else:
            result += " No children)"
        
        return result