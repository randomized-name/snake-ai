def action_to_direction(direction, action):
    x, y = direction
    if action == 0:
        return direction
    elif action == 1:
        return y, -x
    return -y, x