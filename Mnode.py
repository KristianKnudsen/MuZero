import numpy as np

class Mnode:
    def __init__(self, state, parent=None, action=None, children=None, visits=0, value=0):
        self.state = state
        self.parent = parent
        self.children = children or {}  # Dictionary mapping actions to child nodes
        self.visits = visits
        self.value = value
        self.action = action
    
    @staticmethod
    def ucb(node, c_param=1.4):
        if node.visits == 0:
            return np.inf
        
        player = node.state[0]  # 1 or -1
        value_term = player * (node.value / node.visits)
        exploration_term = c_param * np.sqrt(np.log(node.parent.visits) / node.visits)
        
        return value_term + exploration_term
    
    @staticmethod
    def ucb_get_child(children, ucb_function=None):
        """Return the child with the highest UCB value from a dictionary of children"""
        if ucb_function is None:
            ucb_function = Mnode.ucb
        return max(children.values(), key=ucb_function)
    
    @staticmethod
    def add_child(node, child_state, action):

        node = node.copy()
        child = Mnode(child_state, node, action)
        node.children[action] = child
        return node
    
    @staticmethod
    def update_child(node, child):
        children = node.children.copy()
        children[child.action] = child
        
        # Create a new node with updated children dictionary
        new_node = Mnode(
            state=node.state,
            parent=node.parent,
            action=node.action,
            children=children,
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
        result = f"Mnode(state={self.state}, action={self.action}, visits={self.visits}, value={self.value}"
        
        # Add UCB summary of children without recursing deeply
        if self.children:
            children_ucbs = [f"{action}:{Mnode.ucb(child):.3f}" for action, child in self.children.items()]
            children_summary = f", children_ucbs=[{', '.join(children_ucbs)}]"
            result = result + children_summary + ")"
        else:
            result += " No children)"
        
        return result
    
    def copy(self):
        """Create a copy of this node"""
        return Mnode(
            state=self.state,
            parent=self.parent,
            action=self.action,
            children=self.children.copy(),  # Shallow copy of the children dictionary
            visits=self.visits,
            value=self.value
        )