"""Exploration controllers that relinquish control on first sight of the gem."""
from collections import Counter, deque

from rl.oracle_dagger import Teacher


MODES = ('safe_explore', 'local_explore', 'frontier_explore')


class Discovery:
    def __init__(self, mode, budget):
        self.mode = mode
        self.budget = budget
        self.moves = 0
        self.buttons = 0
        self.stuck = False
        self.queue = deque()
        self.visits = Counter()
        self.teacher = None

    def choose(self, selector, proposed, probabilities):
        if selector.gem_known or selector.game.has_gem or self.stuck:
            return None
        if self.queue:
            return self.queue.popleft()
        if self.moves >= self.budget:
            return None
        if self.mode == 'frontier_explore':
            if self.teacher is None:
                self.teacher = Teacher(selector.game, frame_skip=selector.frame_skip)
                self.teacher.seen[:] = selector.seen
                self.teacher.gem_known = selector.gem_known
                self.teacher.door_known = selector.door_known
            action = self.teacher.label()
            if action is None:
                self.stuck = True
                return None
            if self.teacher.queue[0][1] is not None:
                self.moves += 1
            return int(action)

        edges = selector.options()
        if not edges:
            self.stuck = True
            return None
        local = self.mode == 'local_explore'
        terrain = selector._unseen_table() if local else None
        player = selector.game.player

        def preference(edge):
            action = edge.actions[0]
            # Both local controls use the same fallback and deterministic tie-breaks.
            policy = (action == proposed, probabilities[action], -len(edge.actions))
            if not local:
                return policy
            state = edge.state
            gain = selector._gain(terrain, state.player_x + player.w / 2,
                                  state.player_y + player.h / 2)
            return (gain / len(edge.actions), -self.visits[edge.child], *policy)

        best = max(edges, key=preference)
        self.visits[best.child] += 1
        self.moves += 1
        self.queue.extend(best.actions[::selector.frame_skip])
        return self.queue.popleft()

    def advance(self, action):
        self.buttons += 1
        if self.teacher is not None:
            self.teacher.advance(action)
