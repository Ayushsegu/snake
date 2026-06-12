import sys
import time
import random
import heapq
import pygame
from collections import deque

# --- GLOBAL UTILITY DRAWING FUNCTIONS ---
def draw_rounded_panel(surface, rect, bg_color, border_color, border_width=1, border_radius=8):
    """
    Draws a card/panel with a subtle dark drop shadow and rounded corners.
    """
    shadow_rect = pygame.Rect(rect.x + 3, rect.y + 3, rect.width, rect.height)
    pygame.draw.rect(surface, (8, 12, 21), shadow_rect, border_radius=border_radius)
    pygame.draw.rect(surface, bg_color, rect, border_radius=border_radius)
    if border_width > 0:
        pygame.draw.rect(surface, border_color, rect, width=border_width, border_radius=border_radius)

def draw_glowing_circle(surface, color, center, radius, max_alpha=120, glow_radius=10):
    """
    Draws a circle with radial glow transparency layers.
    """
    glow_surf_size = (radius + glow_radius) * 2
    glow_surf = pygame.Surface((glow_surf_size, glow_surf_size), pygame.SRCALPHA)
    cx = radius + glow_radius
    cy = radius + glow_radius
    
    # concentric fading transparency rings
    steps = 4
    for r in range(glow_radius, 0, -glow_radius // steps):
        alpha = int(max_alpha * (1 - r / glow_radius))
        pygame.draw.circle(glow_surf, color + (alpha,), (cx, cy), radius + r)
        
    pygame.draw.circle(glow_surf, color + (255,), (cx, cy), radius)
    surface.blit(glow_surf, (center[0] - cx, center[1] - cy))


# ==========================================
# 1. SNAKE CLASS
# ==========================================
class Snake:
    def __init__(self, cols, rows):
        self.cols = cols
        self.rows = rows
        self.reset()
        
    def reset(self):
        # Spawns snake vertically in the center facing UP
        self.body = [
            (self.cols // 2, self.rows // 2 - 2),
            (self.cols // 2, self.rows // 2 - 1),
            (self.cols // 2, self.rows // 2),
            (self.cols // 2, self.rows // 2 + 1),
            (self.cols // 2, self.rows // 2 + 2)
        ]
        self.direction = (0, -1)  # UP vector
        self.grow_pending = False
        
    def get_head(self):
        return self.body[0]
        
    def get_tail(self):
        return self.body[-1]
        
    def move(self, next_pos=None):
        """
        Moves the snake head. If next_pos is provided (AI Autoplay), shifts head to it.
        Otherwise, shifts in the direction of self.direction (Human Mode).
        """
        if next_pos is not None:
            self.body.insert(0, next_pos)
            head = self.body[0]
            second = self.body[1]
            self.direction = (head[0] - second[0], head[1] - second[1])
        else:
            hx, hy = self.body[0]
            dx, dy = self.direction
            new_head = (hx + dx, hy + dy)
            self.body.insert(0, new_head)
            
        if self.grow_pending:
            self.grow_pending = False
        else:
            self.body.pop()
            
    def grow(self):
        self.grow_pending = True
        
    def check_collision(self, next_pos=None):
        """
        Verifies if next step will result in wall or self body collision.
        """
        if next_pos is not None:
            nx, ny = next_pos
        else:
            hx, hy = self.body[0]
            dx, dy = self.direction
            nx, ny = hx + dx, hy + dy
            
        # Grid bounds check
        if not (0 <= nx < self.cols and 0 <= ny < self.rows):
            return True
            
        # Body collision (excludes last segment unless growing)
        body_to_check = self.body if self.grow_pending else self.body[:-1]
        if (nx, ny) in body_to_check:
            return True
            
        return False


# ==========================================
# 2. FOOD CLASS
# ==========================================
class Food:
    def __init__(self, cols, rows):
        self.cols = cols
        self.rows = rows
        self.position = (0, 0)
        
    def generate(self, snake_body):
        """
        Spawns food at a random grid cell not occupied by the snake.
        """
        body_set = set(snake_body)
        all_cells = [(x, y) for x in range(self.cols) for y in range(self.rows)]
        free_cells = [cell for cell in all_cells if cell not in body_set]
        if free_cells:
            self.position = random.choice(free_cells)
            return True
        return False


# ==========================================
# 3. ASTARPATHFINDER CLASS
# ==========================================
class AStarPathfinder:
    def __init__(self, cols, rows):
        self.cols = cols
        self.rows = rows
        
    def heuristic(self, a, b):
        # Manhattan distance: |x1 - x2| + |y1 - y2|
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
        
    def find_path(self, start, goal, snake_body):
        """
        Implements A* Search Algorithm.
        Evaluation function: f(n) = g(n) + h(n)
        g(n) = distance from start
        h(n) = Manhattan distance to food
        """
        start_time = time.perf_counter()
        obstacles = set(snake_body[:-1])
        
        tie_breaker = 0
        open_set = []
        heapq.heappush(open_set, (0, tie_breaker, start))
        
        parent = {start: None}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}
        
        explored_nodes = []
        explored_set = set()
        
        found = False
        while open_set:
            current_f, _, current = heapq.heappop(open_set)
            
            if current in explored_set:
                continue
            explored_set.add(current)
            explored_nodes.append(current)
            
            if current == goal:
                found = True
                break
                
            cx, cy = current
            for dx, dy in [(0, -1), (1, 0), (0, 1), (-1, 0)]:
                neighbor = (cx + dx, cy + dy)
                nx, ny = neighbor
                
                if 0 <= nx < self.cols and 0 <= ny < self.rows:
                    if neighbor not in obstacles:
                        tentative_g = g_score[current] + 1
                        if neighbor not in g_score or tentative_g < g_score[neighbor]:
                            g_score[neighbor] = tentative_g
                            f_score[neighbor] = tentative_g + self.heuristic(neighbor, goal)
                            tie_breaker += 1
                            heapq.heappush(open_set, (f_score[neighbor], tie_breaker, neighbor))
                            parent[neighbor] = current
                            
        end_time = time.perf_counter()
        time_taken = (end_time - start_time) * 1000.0  # in ms
        
        if found:
            path = []
            curr = goal
            while curr is not None:
                path.append(curr)
                curr = parent[curr]
            path.reverse()
            return path, explored_nodes, time_taken
        else:
            return None, explored_nodes, time_taken


# ==========================================
# 4. BFSPATHFINDER CLASS
# ==========================================
class BFSPathfinder:
    def __init__(self, cols, rows):
        self.cols = cols
        self.rows = rows
        
    def find_path(self, start, goal, snake_body):
        """
        Implements Breadth-First Search (BFS).
        Explores level-by-level using a FIFO Queue.
        Guarantees shortest path on an unweighted grid.
        """
        start_time = time.perf_counter()
        obstacles = set(snake_body[:-1])
        
        queue = deque([start])
        parent = {start: None}
        explored_nodes = []
        explored_set = {start}
        
        found = False
        while queue:
            current = queue.popleft()
            explored_nodes.append(current)
            
            if current == goal:
                found = True
                break
                
            cx, cy = current
            for dx, dy in [(0, -1), (1, 0), (0, 1), (-1, 0)]:
                neighbor = (cx + dx, cy + dy)
                nx, ny = neighbor
                
                if 0 <= nx < self.cols and 0 <= ny < self.rows:
                    if neighbor not in obstacles and neighbor not in explored_set:
                        explored_set.add(neighbor)
                        parent[neighbor] = current
                        queue.append(neighbor)
                        
        end_time = time.perf_counter()
        time_taken = (end_time - start_time) * 1000.0
        
        if found:
            path = []
            curr = goal
            while curr is not None:
                path.append(curr)
                curr = parent[curr]
            path.reverse()
            return path, explored_nodes, time_taken
        else:
            return None, explored_nodes, time_taken

    def flood_fill(self, start, obstacles):
        """
        Counts reachable grid spaces from a start position using a bounded BFS search.
        """
        queue = deque([start])
        visited = {start}
        count = 0
        limit = 150  # Bounded search threshold
        while queue and count < limit:
            curr = queue.popleft()
            count += 1
            cx, cy = curr
            for dx, dy in [(0, -1), (1, 0), (0, 1), (-1, 0)]:
                neighbor = (cx + dx, cy + dy)
                nx, ny = neighbor
                if 0 <= nx < self.cols and 0 <= ny < self.rows:
                    if neighbor not in obstacles and neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
        return count


# ==========================================
# 5. UIBUTTON & SLIDER CLASSES
# ==========================================
class UIButton:
    def __init__(self, x, y, width, height, text, action):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.action = action
        self.hover = False
        self.active = False

    def draw(self, screen, font, bg_color=(51, 65, 85), hover_color=(71, 85, 105), text_color=(248, 250, 252)):
        color = (14, 165, 233) if self.active else (hover_color if self.hover else bg_color)
        t_color = (15, 23, 42) if self.active else text_color
        
        shadow_rect = pygame.Rect(self.rect.x + 1, self.rect.y + 1, self.rect.width, self.rect.height)
        pygame.draw.rect(screen, (8, 12, 21), shadow_rect, border_radius=4)
        
        pygame.draw.rect(screen, color, self.rect, border_radius=4)
        pygame.draw.rect(screen, (71, 85, 105), self.rect, width=1, border_radius=4)
        
        txt_surf = font.render(self.text, True, t_color)
        txt_rect = txt_surf.get_rect(center=self.rect.center)
        screen.blit(txt_surf, txt_rect)

    def check_hover(self, pos):
        self.hover = self.rect.collidepoint(pos)
        return self.hover

    def check_click(self, pos):
        return self.rect.collidepoint(pos)


# ==========================================
# 6. MENU CLASS
# ==========================================
class Menu:
    def __init__(self, screen, font_title, font_btn):
        self.screen = screen
        self.font_title = font_title
        self.font_btn = font_btn
        
        self.buttons = [
            {"label": "Play Manually", "action": "PLAY_HUMAN", "rect": pygame.Rect(490, 260, 300, 50), "hover": False},
            {"label": "Watch AI Play", "action": "PLAY_AI", "rect": pygame.Rect(490, 330, 300, 50), "hover": False},
            {"label": "Exit Game", "action": "EXIT", "rect": pygame.Rect(490, 400, 300, 50), "hover": False}
        ]
        
    def handle_event(self, event):
        if event.type == pygame.MOUSEMOTION:
            pos = event.pos
            for btn in self.buttons:
                btn["hover"] = btn["rect"].collidepoint(pos)
                
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                pos = event.pos
                for btn in self.buttons:
                    if btn["rect"].collidepoint(pos):
                        return btn["action"]
        return None
        
    def draw(self):
        # Slate Background and glowing title card
        title_shadow = self.font_title.render("AI SEARCH VISUALIZER: SNAKE", True, (12, 74, 41))
        self.screen.blit(title_shadow, title_shadow.get_rect(center=(642, 142)))
        
        title_surf = self.font_title.render("AI SEARCH VISUALIZER: SNAKE", True, (34, 197, 94))
        self.screen.blit(title_surf, title_surf.get_rect(center=(640, 140)))
        
        sub_font = pygame.font.SysFont('Helvetica', 15)
        sub_surf = sub_font.render("An Interactive Presentation Tool Comparing BFS and A* Pathfinders", True, (148, 163, 184))
        self.screen.blit(sub_surf, sub_surf.get_rect(center=(640, 188)))
        
        for btn in self.buttons:
            shadow_rect = pygame.Rect(btn["rect"].x + 2, btn["rect"].y + 2, btn["rect"].width, btn["rect"].height)
            pygame.draw.rect(self.screen, (8, 12, 21), shadow_rect, border_radius=6)
            
            bg_color = (71, 85, 105) if btn["hover"] else (51, 65, 85)
            border_color = (148, 163, 184) if btn["hover"] else (71, 85, 105)
            
            pygame.draw.rect(self.screen, bg_color, btn["rect"], border_radius=6)
            pygame.draw.rect(self.screen, border_color, btn["rect"], width=1, border_radius=6)
            
            txt = self.font_btn.render(btn["label"], True, (248, 250, 252))
            self.screen.blit(txt, txt.get_rect(center=btn["rect"].center))


# ==========================================
# 7. GAME CLASS
# ==========================================
class Game:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("AI Search Pathfinding Visualizer & Presentation Suite")
        
        self.screen = pygame.display.set_mode((1280, 720))
        self.clock = pygame.time.Clock()
        self.running = True
        
        self.cols = 30
        self.rows = 30
        self.cell_size = 20
        
        # Instantiate game models
        self.snake = Snake(self.cols, self.rows)
        self.food = Food(self.cols, self.rows)
        
        self.astar_finder = AStarPathfinder(self.cols, self.rows)
        self.bfs_finder = BFSPathfinder(self.cols, self.rows)
        
        # Fonts
        self.font_title = pygame.font.SysFont('Helvetica', 34, bold=True)
        self.font_header = pygame.font.SysFont('Helvetica', 16, bold=True)
        self.font_body = pygame.font.SysFont('Helvetica', 13)
        self.font_body_bold = pygame.font.SysFont('Helvetica', 13, bold=True)
        self.font_metric = pygame.font.SysFont('Helvetica', 22, bold=True)
        self.font_btn = pygame.font.SysFont('Helvetica', 12, bold=True)
        # Game State
        self.state = "MENU"  # "MENU", "SETTINGS", "CONFIRM_MENU", "PLAYING", "PAUSED", "GAME_OVER"
        self.prev_state = "MENU"
        self.menu_cursor = 0
        self.path_vis = True
        self.explored_vis = True
        self.ai_mode = False  # True = AI Autoplay, False = Human Keyboard control
        self.current_algo = "A*"  # "A*" or "BFS"
        
        self.score = 0
        self.high_score = 0
        
        # Search variables
        self.current_path = None
        self.current_explored = []
        self.time_taken = 0.0
        self.search_mode_str = "Pathfinding"
        
        # Interactive Search Frontier Animation Variables
        self.visualizer_state = "IDLE"  # "IDLE", "ANIMATING", "SHOWING_PATH"
        self.anim_explored = []
        self.anim_path = []
        self.anim_limit = 0
        self.anim_time = 0.0
        self.anim_path_ticks = 0
        
        # Step mode / Frame-by-frame
        self.step_mode = False
        self.step_triggered = False
        
        # Help window toggle
        self.show_help = False
        
        # Initialize speed settings
        self.speeds = {
            'V.Slow': 1,
            'Slow': 3,
            'Normal': 10,
            'Fast': 25,
            'V.Fast': 60
        }
        self.current_speed_lbl = 'Normal'
        
        # Benchmark averages database
        self.stats = {
            'A*': {'food': 0, 'steps': 0, 'total_time': 0.0, 'total_nodes': 0, 'total_path_len': 0, 'success': 0, 'failures': 0},
            'BFS': {'food': 0, 'steps': 0, 'total_time': 0.0, 'total_nodes': 0, 'total_path_len': 0, 'success': 0, 'failures': 0}
        }
        
        # UI Sidebar widgets
        self.speed_buttons = [
            UIButton(685, 180, 45, 26, "V.Slow", "V.Slow"),
            UIButton(735, 180, 45, 26, "Slow", "Slow"),
            UIButton(785, 180, 45, 26, "Norm", "Normal"),
            UIButton(835, 180, 45, 26, "Fast", "Fast"),
            UIButton(885, 180, 45, 26, "V.Fast", "V.Fast")
        ]
        
        self.control_buttons = [
            UIButton(685, 215, 110, 28, "Step Mode: Off", "toggle_step_mode"),
            UIButton(805, 215, 125, 28, "Step Frame >", "step_frame"),
            UIButton(690, 530, 235, 28, "Reset Benchmarks", "reset_benchmarks"),
            UIButton(690, 570, 235, 28, "Toggle Play Mode (SPACE)", "toggle_play_mode"),
            UIButton(690, 610, 235, 28, "Switch Pathfinder Algorithm", "toggle_algorithm")
        ]
        
        self.update_active_speed_btn()
        self.last_move_time = pygame.time.get_ticks()

    def update_active_speed_btn(self):
        for btn in self.speed_buttons:
            btn.active = (btn.action == self.current_speed_lbl)

    def reset_game(self):
        self.snake.reset()
        self.food.generate(self.snake.body)
        self.score = 0
        
        # Visualizer variables clean
        self.visualizer_state = "IDLE"
        self.current_path = None
        self.current_explored = []
        self.time_taken = 0.0
        self.search_mode_str = "Pathfinding"
        self.last_move_time = pygame.time.get_ticks()

    def get_menu_rects(self):
        """
        Returns list of pygame.Rect objects for the current menu state's options.
        """
        rects = []
        if self.state == "MENU":
            # 4 buttons centered on screen
            for idx in range(4):
                rects.append(pygame.Rect(490, 260 + idx * 70, 300, 50))
        elif self.state == "SETTINGS":
            # 4 row items + 1 back button
            for idx in range(4):
                rects.append(pygame.Rect(440, 230 + idx * 55, 400, 40))
            rects.append(pygame.Rect(490, 460, 300, 45))  # Back button
        elif self.state == "PAUSED":
            # 4 options centered on grid board (board is X:40 to 640, Y:80 to 680)
            # board center: X=340, Y=380
            for idx in range(4):
                rects.append(pygame.Rect(190, 250 + idx * 60, 300, 45))
        elif self.state == "GAME_OVER":
            # 3 options centered on grid board
            for idx in range(3):
                rects.append(pygame.Rect(190, 290 + idx * 60, 300, 45))
        elif self.state == "CONFIRM_MENU":
            # 2 options Yes / No
            rects.append(pygame.Rect(440, 330, 180, 45))  # Yes
            rects.append(pygame.Rect(660, 330, 180, 45))  # No
        return rects

    def draw_menu_button(self, rect, text, is_selected, is_hovered):
        """
        Draws a styled button with interactive hover/select lighting.
        """
        # Shadow
        shadow_rect = pygame.Rect(rect.x + 2, rect.y + 2, rect.width, rect.height)
        pygame.draw.rect(self.screen, (8, 12, 21), shadow_rect, border_radius=6)
        
        # Interactive lighting color
        if is_selected:
            bg_color = (14, 165, 233)  # Sky blue
            text_color = (15, 23, 42)  # Slate dark
            border_color = (56, 189, 248)  # Light blue
        elif is_hovered:
            bg_color = (71, 85, 105)  # Hover slate
            text_color = (248, 250, 252)  # Near white
            border_color = (148, 163, 184)  # Light slate border
        else:
            bg_color = (51, 65, 85)  # Slate blue
            text_color = (248, 250, 252)  # Near white
            border_color = (71, 85, 105)  # Dark border
            
        pygame.draw.rect(self.screen, bg_color, rect, border_radius=6)
        pygame.draw.rect(self.screen, border_color, rect, width=1, border_radius=6)
        
        txt_surf = self.font_btn.render(text, True, text_color)
        txt_rect = txt_surf.get_rect(center=rect.center)
        self.screen.blit(txt_surf, txt_rect)

    def draw_main_menu(self):
        """
        Renders the modern Main Menu.
        """
        # Glowing title card
        title_shadow = self.font_title.render("AI SEARCH VISUALIZER: SNAKE", True, (12, 74, 41))
        self.screen.blit(title_shadow, title_shadow.get_rect(center=(642, 142)))
        
        title_surf = self.font_title.render("AI SEARCH VISUALIZER: SNAKE", True, (34, 197, 94))
        self.screen.blit(title_surf, title_surf.get_rect(center=(640, 140)))
        
        sub_font = pygame.font.SysFont('Helvetica', 15)
        sub_surf = sub_font.render("An Interactive Presentation Tool Comparing BFS and A* Pathfinders", True, (148, 163, 184))
        self.screen.blit(sub_surf, sub_surf.get_rect(center=(640, 188)))
        
        options = ["Play Manually", "Watch AI Play", "Settings", "Exit"]
        rects = self.get_menu_rects()
        mouse_pos = pygame.mouse.get_pos()
        
        for idx, rect in enumerate(rects):
            is_selected = (idx == self.menu_cursor)
            is_hovered = rect.collidepoint(mouse_pos)
            self.draw_menu_button(rect, options[idx], is_selected, is_hovered)

    def draw_settings_menu(self):
        """
        Renders the visualizer configuration panel.
        """
        # Outer Title
        title_surf = self.font_title.render("VISUALIZER SETTINGS", True, (34, 197, 94))
        self.screen.blit(title_surf, title_surf.get_rect(center=(640, 110)))
        
        # Slate panel card behind settings
        panel_rect = pygame.Rect(390, 160, 500, 385)
        draw_rounded_panel(self.screen, panel_rect, (30, 41, 59), (71, 85, 105))
        
        # Display settings values
        speed_lbl = self.current_speed_lbl
        algo_lbl = self.current_algo
        path_lbl = "ON" if self.path_vis else "OFF"
        exp_lbl = "ON" if self.explored_vis else "OFF"
        
        settings_data = [
            ("Snake Game Speed", f"< {speed_lbl} >"),
            ("Active AI Algorithm", f"< {algo_lbl} >"),
            ("Path Visualization", f"< {path_lbl} >"),
            ("Explored Nodes Vis", f"< {exp_lbl} >"),
            ("Back to Main Menu", "")
        ]
        
        rects = self.get_menu_rects()
        mouse_pos = pygame.mouse.get_pos()
        
        for idx, (label, val_str) in enumerate(settings_data):
            rect = rects[idx]
            is_selected = (idx == self.menu_cursor)
            is_hovered = rect.collidepoint(mouse_pos)
            
            if idx == 4:
                # Back button
                self.draw_menu_button(rect, label, is_selected, is_hovered)
            else:
                # Row selection highlight
                row_bg = (51, 65, 85) if is_selected else (21, 30, 47)
                row_border = (14, 165, 233) if is_selected else (71, 85, 105)
                pygame.draw.rect(self.screen, row_bg, rect, border_radius=4)
                pygame.draw.rect(self.screen, row_border, rect, width=1, border_radius=4)
                
                # Text labels color
                text_color = (56, 189, 248) if is_selected else (248, 250, 252)
                lbl_surf = self.font_body_bold.render(label, True, text_color)
                self.screen.blit(lbl_surf, (rect.x + 15, rect.y + 13))
                
                # Right align the value string
                val_color = (234, 179, 8) if is_selected else (148, 163, 184)
                val_surf = self.font_body_bold.render(val_str, True, val_color)
                self.screen.blit(val_surf, (rect.right - 15 - val_surf.get_width(), rect.y + 13))
                
        # Interactive footer instruction text
        if self.menu_cursor < 4:
            help_msg = "Use Left/Right Arrow Keys or Click to Adjust Value"
        else:
            help_msg = "Press Enter/Space or Click to Return to Main Menu"
        help_surf = self.font_body.render(help_msg, True, (148, 163, 184))
        self.screen.blit(help_surf, help_surf.get_rect(center=(640, 520)))

    def draw_confirm_menu(self):
        """
        Renders the warning modal dialog overlay.
        """
        # Outer dialog box container
        dialog_rect = pygame.Rect(390, 200, 500, 230)
        draw_rounded_panel(self.screen, dialog_rect, (30, 41, 59), (239, 68, 68), border_width=2, border_radius=8)
        
        # Alert warning indicator icon / text
        warn_title = self.font_title.render("RETURN TO MAIN MENU?", True, (248, 250, 252))
        self.screen.blit(warn_title, (dialog_rect.x + 250 - warn_title.get_width() // 2, dialog_rect.y + 35))
        
        warn_desc = self.font_body.render("Warning: This will reset your active game session progress.", True, (251, 146, 60))
        self.screen.blit(warn_desc, (dialog_rect.x + 250 - warn_desc.get_width() // 2, dialog_rect.y + 85))
        
        rects = self.get_menu_rects()
        mouse_pos = pygame.mouse.get_pos()
        
        # Yes / No buttons
        options = ["Yes (Return)", "No (Go Back)"]
        for idx, rect in enumerate(rects):
            is_selected = (idx == self.menu_cursor)
            is_hovered = rect.collidepoint(mouse_pos)
            
            # Draw Yes as rose/danger highlight, No as slate/normal
            if idx == 0 and (is_selected or is_hovered):
                # Highlight Yes with a nice Rose alert color
                self.draw_menu_button(rect, options[idx], is_selected, is_hovered)
                if is_selected:
                    # override with rose color
                    pygame.draw.rect(self.screen, (244, 63, 94), rect, border_radius=6)
                    pygame.draw.rect(self.screen, (251, 113, 133), rect, width=1, border_radius=6)
                    txt_surf = self.font_btn.render(options[idx], True, (15, 23, 42))
                    self.screen.blit(txt_surf, txt_surf.get_rect(center=rect.center))
            else:
                self.draw_menu_button(rect, options[idx], is_selected, is_hovered)

    def draw_pause_menu(self):
        """
        Draws Pause Menu overlays on top of the grid board.
        """
        grid_rect = pygame.Rect(40, 80, self.cols * self.cell_size, self.rows * self.cell_size)
        
        # Grid overlay surface
        overlay = pygame.Surface((grid_rect.width, grid_rect.height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        self.screen.blit(overlay, (grid_rect.x, grid_rect.y))
        
        # Title "PAUSED"
        p_title = self.font_title.render("GAME PAUSED", True, (248, 250, 252))
        self.screen.blit(p_title, (grid_rect.x + grid_rect.width // 2 - p_title.get_width() // 2, grid_rect.y + 70))
        
        options = ["Resume Game", "Restart Game", "Return to Main Menu", "Exit"]
        rects = self.get_menu_rects()
        mouse_pos = pygame.mouse.get_pos()
        
        for idx, rect in enumerate(rects):
            is_selected = (idx == self.menu_cursor)
            is_hovered = rect.collidepoint(mouse_pos)
            self.draw_menu_button(rect, options[idx], is_selected, is_hovered)

    def draw_game_over_menu(self):
        """
        Draws Game Over overlays on top of the grid board.
        """
        grid_rect = pygame.Rect(40, 80, self.cols * self.cell_size, self.rows * self.cell_size)
        
        overlay = pygame.Surface((grid_rect.width, grid_rect.height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 195))
        self.screen.blit(overlay, (grid_rect.x, grid_rect.y))
        
        # Title "GAME OVER"
        go_title = self.font_title.render("GAME OVER", True, (244, 63, 94))
        self.screen.blit(go_title, (grid_rect.x + grid_rect.width // 2 - go_title.get_width() // 2, grid_rect.y + 60))
        
        # Scores banner
        score_str = f"Final Score: {self.score}   |   High Score: {self.high_score}"
        score_surf = self.font_header.render(score_str, True, (248, 250, 252))
        self.screen.blit(score_surf, (grid_rect.x + grid_rect.width // 2 - score_surf.get_width() // 2, grid_rect.y + 120))
        
        options = ["Play Again", "Return to Main Menu", "Exit"]
        rects = self.get_menu_rects()
        mouse_pos = pygame.mouse.get_pos()
        
        for idx, rect in enumerate(rects):
            is_selected = (idx == self.menu_cursor)
            is_hovered = rect.collidepoint(mouse_pos)
            self.draw_menu_button(rect, options[idx], is_selected, is_hovered)

    def handle_human_input(self, key):
        if len(self.snake.body) > 1:
            hx, hy = self.snake.body[0]
            nx, ny = self.snake.body[1]
            curr_dir = (hx - nx, hy - ny)
        else:
            curr_dir = self.snake.direction
            
        if key in [pygame.K_UP, pygame.K_w] and curr_dir != (0, 1):
            self.snake.direction = (0, -1)
        elif key in [pygame.K_DOWN, pygame.K_s] and curr_dir != (0, -1):
            self.snake.direction = (0, 1)
        elif key in [pygame.K_LEFT, pygame.K_a] and curr_dir != (1, 0):
            self.snake.direction = (-1, 0)
        elif key in [pygame.K_RIGHT, pygame.K_d] and curr_dir != (-1, 0):
            self.snake.direction = (1, 0)

    def run_pathfinder(self):
        """
        Executes selected pathfinder algorithm.
        """
        head = self.snake.get_head()
        goal = self.food.position
        body = self.snake.body
        
        if self.current_algo == "A*":
            path, explored, exec_time = self.astar_finder.find_path(head, goal, body)
        else:
            path, explored, exec_time = self.bfs_finder.find_path(head, goal, body)
            
        return path, explored, exec_time

    def get_survival_move(self):
        """
        Runs BFS search tail-following safety routine.
        """
        head = self.snake.get_head()
        tail = self.snake.get_tail()
        obstacles = set(self.snake.body[:-1])
        
        # bfs to tail tip
        tail_obstacles = obstacles - {tail}
        path, _, _ = self.bfs_finder.find_path(head, tail, self.snake.body)
        if path and len(path) > 1:
            return path[1], "Tail-Following Safety"
            
        # flood fill fallback
        best_neighbor = None
        max_area = -1
        cx, cy = head
        for dx, dy in [(0, -1), (1, 0), (0, 1), (-1, 0)]:
            neighbor = (cx + dx, cy + dy)
            nx, ny = neighbor
            if 0 <= nx < self.cols and 0 <= ny < self.rows:
                if neighbor not in obstacles:
                    area = self.bfs_finder.flood_fill(neighbor, obstacles)
                    if area > max_area:
                        max_area = area
                        best_neighbor = neighbor
        if best_neighbor:
            return best_neighbor, "Flood-Fill Survival"
        return None, "Deadend Trap"

    def log_stats(self, success, nodes, exec_time, path_len):
        stat = self.stats[self.current_algo]
        stat['steps'] += 1
        stat['total_time'] += exec_time
        stat['total_nodes'] += nodes
        if success:
            stat['success'] += 1
            stat['total_path_len'] += path_len
        else:
            stat['failures'] += 1

    def _settings_cycle(self, direction):
        """Cycle a settings row value left (-1) or right (+1)."""
        speed_order = ['V.Slow', 'Slow', 'Normal', 'Fast', 'V.Fast']
        if self.menu_cursor == 0:          # Speed
            idx = speed_order.index(self.current_speed_lbl)
            self.current_speed_lbl = speed_order[(idx + direction) % len(speed_order)]
            self.update_active_speed_btn()
        elif self.menu_cursor == 1:        # Algorithm
            self.current_algo = 'BFS' if self.current_algo == 'A*' else 'A*'
            self.reset_visualizer_state()
        elif self.menu_cursor == 2:        # Path vis
            self.path_vis = not self.path_vis
        elif self.menu_cursor == 3:        # Explored vis
            self.explored_vis = not self.explored_vis

    def handle_events(self):
        mouse_pos = pygame.mouse.get_pos()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

            # ── KEYBOARD ──────────────────────────────────────────────
            elif event.type == pygame.KEYDOWN:

                # Help overlay (global)
                if event.key == pygame.K_h and self.state not in ("MENU", "SETTINGS"):
                    self.show_help = not self.show_help
                    continue

                if self.show_help:
                    if event.key == pygame.K_ESCAPE:
                        self.show_help = False
                    continue

                # ── MAIN MENU ──
                if self.state == "MENU":
                    num_opts = 4
                    if event.key == pygame.K_UP:
                        self.menu_cursor = (self.menu_cursor - 1) % num_opts
                    elif event.key == pygame.K_DOWN:
                        self.menu_cursor = (self.menu_cursor + 1) % num_opts
                    elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                        self._activate_main_menu(self.menu_cursor)

                # ── SETTINGS ──
                elif self.state == "SETTINGS":
                    num_opts = 5
                    if event.key == pygame.K_UP:
                        self.menu_cursor = (self.menu_cursor - 1) % num_opts
                    elif event.key == pygame.K_DOWN:
                        self.menu_cursor = (self.menu_cursor + 1) % num_opts
                    elif event.key in (pygame.K_LEFT,):
                        if self.menu_cursor < 4:
                            self._settings_cycle(-1)
                    elif event.key in (pygame.K_RIGHT,):
                        if self.menu_cursor < 4:
                            self._settings_cycle(1)
                    elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                        if self.menu_cursor == 4:
                            self.menu_cursor = 0
                            self.state = "MENU"
                        else:
                            self._settings_cycle(1)
                    elif event.key == pygame.K_ESCAPE:
                        self.menu_cursor = 0
                        self.state = "MENU"

                # ── CONFIRM DIALOG ──
                elif self.state == "CONFIRM_MENU":
                    if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                        self.menu_cursor = 1 - self.menu_cursor
                    elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                        self._activate_confirm_menu(self.menu_cursor)
                    elif event.key == pygame.K_ESCAPE:
                        self.state = self.prev_state
                        self.menu_cursor = 0

                # ── PAUSED ──
                elif self.state == "PAUSED":
                    num_opts = 4
                    if event.key == pygame.K_UP:
                        self.menu_cursor = (self.menu_cursor - 1) % num_opts
                    elif event.key == pygame.K_DOWN:
                        self.menu_cursor = (self.menu_cursor + 1) % num_opts
                    elif event.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_p):
                        self._activate_pause_menu(self.menu_cursor)
                    elif event.key == pygame.K_ESCAPE:
                        self.prev_state = "PAUSED"
                        self.menu_cursor = 0
                        self.state = "CONFIRM_MENU"

                # ── GAME OVER ──
                elif self.state == "GAME_OVER":
                    num_opts = 3
                    if event.key == pygame.K_UP:
                        self.menu_cursor = (self.menu_cursor - 1) % num_opts
                    elif event.key == pygame.K_DOWN:
                        self.menu_cursor = (self.menu_cursor + 1) % num_opts
                    elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                        self._activate_game_over_menu(self.menu_cursor)

                # ── PLAYING ──
                elif self.state == "PLAYING":
                    if event.key == pygame.K_ESCAPE:
                        self.prev_state = "PLAYING"
                        self.menu_cursor = 0
                        self.state = "CONFIRM_MENU"
                    elif event.key == pygame.K_p:
                        self.menu_cursor = 0
                        self.state = "PAUSED"
                    elif event.key == pygame.K_1:
                        self.current_algo = "A*"
                        self.reset_visualizer_state()
                    elif event.key == pygame.K_2:
                        self.current_algo = "BFS"
                        self.reset_visualizer_state()
                    elif event.key == pygame.K_q:
                        self.current_speed_lbl = "V.Slow"
                        self.update_active_speed_btn()
                    elif event.key == pygame.K_w:
                        self.current_speed_lbl = "Slow"
                        self.update_active_speed_btn()
                    elif event.key == pygame.K_e:
                        self.current_speed_lbl = "Normal"
                        self.update_active_speed_btn()
                    elif event.key == pygame.K_r:
                        self.current_speed_lbl = "Fast"
                        self.update_active_speed_btn()
                    elif event.key == pygame.K_t:
                        self.current_speed_lbl = "V.Fast"
                        self.update_active_speed_btn()
                    elif event.key == pygame.K_f:
                        self.step_mode = not self.step_mode
                        self.control_buttons[0].text = "Step Mode: On" if self.step_mode else "Step Mode: Off"
                    elif event.key == pygame.K_s and self.step_mode:
                        self.step_triggered = True
                    elif event.key == pygame.K_SPACE:
                        self.ai_mode = not self.ai_mode
                        self.reset_visualizer_state()
                    else:
                        if not self.ai_mode:
                            self.handle_human_input(event.key)

            # ── MOUSE CLICK ───────────────────────────────────────────
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.show_help:
                    self.show_help = False
                    continue

                if self.state == "MENU":
                    rects = self.get_menu_rects()
                    for idx, rect in enumerate(rects):
                        if rect.collidepoint(mouse_pos):
                            self.menu_cursor = idx
                            self._activate_main_menu(idx)

                elif self.state == "SETTINGS":
                    rects = self.get_menu_rects()
                    for idx, rect in enumerate(rects):
                        if rect.collidepoint(mouse_pos):
                            self.menu_cursor = idx
                            if idx == 4:
                                self.menu_cursor = 0
                                self.state = "MENU"
                            else:
                                self._settings_cycle(1)

                elif self.state == "CONFIRM_MENU":
                    rects = self.get_menu_rects()
                    for idx, rect in enumerate(rects):
                        if rect.collidepoint(mouse_pos):
                            self.menu_cursor = idx
                            self._activate_confirm_menu(idx)

                elif self.state == "PAUSED":
                    rects = self.get_menu_rects()
                    for idx, rect in enumerate(rects):
                        if rect.collidepoint(mouse_pos):
                            self.menu_cursor = idx
                            self._activate_pause_menu(idx)

                elif self.state == "GAME_OVER":
                    rects = self.get_menu_rects()
                    for idx, rect in enumerate(rects):
                        if rect.collidepoint(mouse_pos):
                            self.menu_cursor = idx
                            self._activate_game_over_menu(idx)

                elif self.state == "PLAYING":
                    # Help banner button
                    help_rect = pygame.Rect(1140, 15, 100, 30)
                    if help_rect.collidepoint(mouse_pos):
                        self.show_help = True
                        continue
                    for btn in self.speed_buttons:
                        if btn.check_click(mouse_pos):
                            self.current_speed_lbl = btn.action
                            self.update_active_speed_btn()
                            self.reset_visualizer_state()
                    for btn in self.control_buttons:
                        if btn.check_click(mouse_pos):
                            if btn.action == "toggle_step_mode":
                                self.step_mode = not self.step_mode
                                btn.text = "Step Mode: On" if self.step_mode else "Step Mode: Off"
                            elif btn.action == "step_frame":
                                if self.step_mode:
                                    self.step_triggered = True
                            elif btn.action == "reset_benchmarks":
                                for alg in self.stats:
                                    self.stats[alg] = {'food': 0, 'steps': 0, 'total_time': 0.0,
                                                       'total_nodes': 0, 'total_path_len': 0,
                                                       'success': 0, 'failures': 0}
                            elif btn.action == "toggle_play_mode":
                                self.ai_mode = not self.ai_mode
                                self.reset_visualizer_state()
                            elif btn.action == "toggle_algorithm":
                                self.current_algo = "BFS" if self.current_algo == "A*" else "A*"
                                self.reset_visualizer_state()

            # ── MOUSE MOTION ──────────────────────────────────────────
            elif event.type == pygame.MOUSEMOTION:
                if self.state == "PLAYING":
                    for btn in self.speed_buttons:
                        btn.check_hover(mouse_pos)
                    for btn in self.control_buttons:
                        btn.check_hover(mouse_pos)

    # ── Menu action dispatchers ─────────────────────────────────────────────
    def _activate_main_menu(self, idx):
        if idx == 0:    # Play Manually
            self.ai_mode = False
            self.reset_game()
            self.menu_cursor = 0
            self.state = "PLAYING"
        elif idx == 1:  # Watch AI Play
            self.ai_mode = True
            self.reset_game()
            self.menu_cursor = 0
            self.state = "PLAYING"
        elif idx == 2:  # Settings
            self.menu_cursor = 0
            self.state = "SETTINGS"
        elif idx == 3:  # Exit
            self.running = False

    def _activate_confirm_menu(self, idx):
        if idx == 0:    # Yes – return to menu
            self.reset_game()
            self.menu_cursor = 0
            self.state = "MENU"
        else:           # No – go back
            self.state = self.prev_state
            self.menu_cursor = 0

    def _activate_pause_menu(self, idx):
        if idx == 0:    # Resume
            self.last_move_time = pygame.time.get_ticks()
            self.menu_cursor = 0
            self.state = "PLAYING"
        elif idx == 1:  # Restart
            self.reset_game()
            self.menu_cursor = 0
            self.state = "PLAYING"
        elif idx == 2:  # Return to Main Menu (confirm)
            self.prev_state = "PAUSED"
            self.menu_cursor = 0
            self.state = "CONFIRM_MENU"
        elif idx == 3:  # Exit
            self.running = False

    def _activate_game_over_menu(self, idx):
        if idx == 0:    # Play Again
            self.reset_game()
            self.menu_cursor = 0
            self.state = "PLAYING"
        elif idx == 1:  # Return to Main Menu
            self.reset_game()
            self.menu_cursor = 0
            self.state = "MENU"
        elif idx == 2:  # Exit
            self.running = False

    def reset_visualizer_state(self):
        self.visualizer_state = "IDLE"
        self.current_path = None
        self.current_explored = []
        self.time_taken = 0.0
        self.search_mode_str = "Pathfinding"
        self.last_move_time = pygame.time.get_ticks()

    def update(self):
        if self.state != "PLAYING" or self.show_help:
            return
            
        current_time = pygame.time.get_ticks()
        move_delay = 1000.0 / self.speeds[self.current_speed_lbl]
        
        # A. Visualizer Search Frontier Animation State-Machine
        if self.visualizer_state == "ANIMATING":
            # Increment step search expansion count
            step_size = 1 if self.current_speed_lbl == 'V.Slow' else 6
            self.anim_limit += step_size
            
            if self.anim_limit >= len(self.anim_explored):
                self.anim_limit = len(self.anim_explored)
                # Frontier reach goal -> show path briefly
                if self.anim_path:
                    self.visualizer_state = "SHOWING_PATH"
                    self.anim_path_ticks = 12 if self.current_speed_lbl == 'V.Slow' else 6
                else:
                    # No path to animate -> step directly to survival
                    self.execute_visualized_move()
            return
            
        elif self.visualizer_state == "SHOWING_PATH":
            self.anim_path_ticks -= 1
            if self.anim_path_ticks <= 0:
                self.execute_visualized_move()
            return
            
        # B. Idle State -> Tick calculation checks
        if self.visualizer_state == "IDLE":
            step_ready = False
            
            if self.step_mode:
                if self.step_triggered:
                    self.step_triggered = False
                    step_ready = True
            else:
                if current_time - self.last_move_time >= move_delay:
                    self.last_move_time = current_time
                    step_ready = True
                    
            if step_ready:
                if self.ai_mode:
                    # Run search calculation
                    path, explored, exec_time = self.run_pathfinder()
                    
                    # Log Benchmark statistics
                    path_found = path is not None and len(path) > 1
                    self.log_stats(path_found, len(explored), exec_time, len(path)-1 if path_found else 0)
                    
                    # Check if animation is appropriate (Slow/V.Slow or Frame-by-Frame Mode)
                    if self.current_speed_lbl in ['V.Slow', 'Slow'] or self.step_mode:
                        self.visualizer_state = "ANIMATING"
                        self.anim_limit = 0
                        self.anim_explored = explored
                        self.anim_path = path
                        self.anim_time = exec_time
                        
                        # Set HUD variables immediately for presentation feedback
                        self.current_explored = explored
                        self.current_path = path
                        self.time_taken = exec_time
                        self.search_mode_str = "Pathfinding" if path_found else "Searching Frontier..."
                    else:
                        # Fast/Normal modes -> execute immediately
                        self.current_explored = explored
                        self.current_path = path
                        self.time_taken = exec_time
                        self.anim_path = path
                        self.execute_visualized_move()
                else:
                    # Human Control mode step
                    if self.snake.check_collision():
                        self.state = "GAME_OVER"
                    else:
                        self.snake.move()
                        
                    # Check food consumption
                    head = self.snake.get_head()
                    if head == self.food.position:
                        self.snake.grow()
                        self.score += 1
                        if self.score > self.high_score:
                            self.high_score = self.score
                        self.food.generate(self.snake.body)

    def execute_visualized_move(self):
        """
        Executes structural snake coordinate shift based on animation outcomes.
        """
        next_pos = None
        if self.anim_path and len(self.anim_path) > 1:
            next_pos = self.anim_path[1]
            self.search_mode_str = "Pathfinding"
        else:
            # Survival Mode safety path calculation
            survival_pos, survival_desc = self.get_survival_move()
            next_pos = survival_pos
            self.current_path = None
            self.search_mode_str = f"Survival ({survival_desc})"
            
        if next_pos is not None:
            self.snake.move(next_pos)
            self.visualizer_state = "IDLE"
            self.last_move_time = pygame.time.get_ticks()
            
            # Check food consumption
            head = self.snake.get_head()
            if head == self.food.position:
                self.snake.grow()
                self.score += 1
                self.stats[self.current_algo]['food'] += 1
                if self.score > self.high_score:
                    self.high_score = self.score
                
                # generate next food
                success = self.food.generate(self.snake.body)
                if not success:
                    self.state = "GAME_OVER"
        else:
            self.state = "GAME_OVER"
            self.visualizer_state = "IDLE"

    def draw_grid(self):
        grid_rect = pygame.Rect(40, 80, self.cols * self.cell_size, self.rows * self.cell_size)
        pygame.draw.rect(self.screen, (9, 15, 30), grid_rect)
        
        # 1. Draw Explored Nodes Frontier overlay (Sky Blue, alpha)
        if self.ai_mode and self.explored_vis:
            explored_surf = pygame.Surface((self.cols * self.cell_size, self.rows * self.cell_size), pygame.SRCALPHA)
            
            # Determine which sublist of nodes to draw (animated vs static)
            if self.visualizer_state == "ANIMATING":
                nodes_to_draw = self.anim_explored[:self.anim_limit]
            else:
                nodes_to_draw = self.current_explored
                
            for node in nodes_to_draw:
                nx, ny = node
                pygame.draw.rect(explored_surf, (14, 165, 233, 45), (nx * self.cell_size, ny * self.cell_size, self.cell_size, self.cell_size))
            self.screen.blit(explored_surf, (40, 80))
            
        # 2. Draw Grid Mesh Lines
        for col in range(self.cols + 1):
            pygame.draw.line(self.screen, (23, 37, 55), (40 + col * self.cell_size, 80), (40 + col * self.cell_size, 80 + self.rows * self.cell_size), 1)
        for row in range(self.rows + 1):
            pygame.draw.line(self.screen, (23, 37, 55), (40, 80 + row * self.cell_size), (40 + self.cols * self.cell_size, 80 + row * self.cell_size), 1)
            
        # Draw grid panel outline
        pygame.draw.rect(self.screen, (71, 85, 105), grid_rect, width=2, border_radius=2)
        
        # 3. Draw Pathfinder Route line (Gold)
        # Hide route drawing during expansion animation until goal is connected
        if self.ai_mode and self.path_vis and (self.visualizer_state in ["SHOWING_PATH", "IDLE"]):
            draw_path = self.anim_path if self.visualizer_state == "SHOWING_PATH" else self.current_path
            
            if draw_path and len(draw_path) > 1:
                path_points = []
                for cell in draw_path:
                    cx = 40 + cell[0] * self.cell_size + self.cell_size // 2
                    cy = 80 + cell[1] * self.cell_size + self.cell_size // 2
                    path_points.append((cx, cy))
                pygame.draw.lines(self.screen, (234, 179, 8), False, path_points, width=3)
                for pt in path_points:
                    pygame.draw.circle(self.screen, (234, 179, 8), pt, 2)
                    
        # 4. Draw Food (Goal Node)
        fx, fy = self.food.position
        food_cx = 40 + fx * self.cell_size + self.cell_size // 2
        food_cy = 80 + fy * self.cell_size + self.cell_size // 2
        draw_glowing_circle(self.screen, (239, 68, 68), (food_cx, food_cy), radius=6, max_alpha=100, glow_radius=8)
        # Apple stem leaf
        pygame.draw.ellipse(self.screen, (34, 197, 94), (food_cx - 1, food_cy - 9, 3, 5))
        
        # 5. Draw Snake (Start Node at Head)
        for idx, segment in enumerate(self.snake.body):
            sx, sy = segment
            cell_rect = pygame.Rect(40 + sx * self.cell_size + 1, 80 + sy * self.cell_size + 1, self.cell_size - 2, self.cell_size - 2)
            
            if idx == 0:
                color = (34, 197, 94)  # Emerald green head
            else:
                # Emerald-to-Teal body gradient blend formula
                t = idx / (len(self.snake.body) - 1) if len(self.snake.body) > 1 else 1.0
                r = int(16 * (1 - t) + 20 * t)
                g = int(185 * (1 - t) + 184 * t)
                b = int(129 * (1 - t) + 166 * t)
                color = (r, g, b)
                
            pygame.draw.rect(self.screen, color, cell_rect, border_radius=4)
            
            # Draw Head Eyes pointing in direction
            if idx == 0:
                head_cx = 40 + sx * self.cell_size + self.cell_size // 2
                head_cy = 80 + sy * self.cell_size + self.cell_size // 2
                
                v_x, v_y = self.snake.direction
                if v_x == 0 and v_y == 0:
                    v_y = -1
                    
                eye_offset = 4
                if v_x != 0:
                    eye1 = (head_cx + v_x * 4, head_cy - eye_offset)
                    eye2 = (head_cx + v_x * 4, head_cy + eye_offset)
                else:
                    eye1 = (head_cx - eye_offset, head_cy + v_y * 4)
                    eye2 = (head_cx + eye_offset, head_cy + v_y * 4)
                    
                pygame.draw.circle(self.screen, (248, 250, 252), eye1, 2)
                pygame.draw.circle(self.screen, (248, 250, 252), eye2, 2)
                pygame.draw.circle(self.screen, (15, 23, 42), eye1, 1)
                pygame.draw.circle(self.screen, (15, 23, 42), eye2, 1)

        # Pause / Game-Over overlays are now drawn by dedicated methods called from run()

    def draw_left_sidebar(self):
        """
        Renders Card 1 (Scores & Speeds) and Card 2 (Cumulative Benchmarks).
        """
        # Card 1 Panel
        c1_rect = pygame.Rect(670, 80, 270, 230)
        draw_rounded_panel(self.screen, c1_rect, (30, 41, 59), (71, 85, 105))
        
        c1_title = self.font_header.render("SIMULATION PANEL", True, (248, 250, 252))
        self.screen.blit(c1_title, (685, 95))
        
        # Scores grid
        draw_rounded_panel(self.screen, pygame.Rect(685, 120, 110, 48), (21, 30, 47), (71, 85, 105), border_width=1, border_radius=4)
        lbl_sc = pygame.font.SysFont('Helvetica', 9, bold=True).render("SCORE", True, (148, 163, 184))
        self.screen.blit(lbl_sc, (693, 124))
        val_sc = self.font_metric.render(str(self.score), True, (34, 197, 94))
        self.screen.blit(val_sc, (693, 137))
        
        draw_rounded_panel(self.screen, pygame.Rect(815, 120, 110, 48), (21, 30, 47), (71, 85, 105), border_width=1, border_radius=4)
        lbl_hs = pygame.font.SysFont('Helvetica', 9, bold=True).render("HIGH SCORE", True, (148, 163, 184))
        self.screen.blit(lbl_hs, (823, 124))
        val_hs = self.font_metric.render(str(self.high_score), True, (56, 189, 248))
        self.screen.blit(val_hs, (823, 137))
        
        # Speed buttons
        for btn in self.speed_buttons:
            btn.draw(self.screen, self.font_btn)
            
        # Frame step buttons
        for btn in self.control_buttons[:2]:
            # Disable Step Frame button visually if not in step mode
            if btn.action == "step_frame":
                btn.bg_color = (51, 65, 85) if self.step_mode else (30, 41, 59)
                btn.text_color = (248, 250, 252) if self.step_mode else (148, 163, 184)
            btn.draw(self.screen, self.font_btn)
            
        # Card 2 Panel (Comparison table)
        c2_rect = pygame.Rect(670, 325, 270, 355)
        draw_rounded_panel(self.screen, c2_rect, (30, 41, 59), (71, 85, 105))
        
        c2_title = self.font_header.render("CUMULATIVE BENCHMARKS", True, (248, 250, 252))
        self.screen.blit(c2_title, (685, 340))
        
        # Table Headers row
        pygame.draw.rect(self.screen, (51, 65, 85), (685, 365, 240, 22), border_radius=3)
        self.screen.blit(self.font_body_bold.render("METRIC", True, (248, 250, 252)), (690, 368))
        self.screen.blit(self.font_body_bold.render("A* (1)", True, (248, 250, 252)), (790, 368))
        self.screen.blit(self.font_body_bold.render("BFS (2)", True, (248, 250, 252)), (860, 368))
        
        # Table Rows data calculation
        metrics_rows = ['Steps Taken', 'Food Eaten', 'Avg Explored', 'Avg Time', 'Success Rate']
        y_pos = 392
        
        for idx, row in enumerate(metrics_rows):
            # Alternating row colors
            row_bg = (21, 30, 47) if idx % 2 == 0 else (30, 41, 59)
            pygame.draw.rect(self.screen, row_bg, (685, y_pos, 240, 22), border_radius=3)
            
            # Draw row label
            lbl_surf = self.font_body.render(row, True, (148, 163, 184))
            self.screen.blit(lbl_surf, (690, y_pos + 3))
            
            # Math values
            vals = []
            for alg in ['A*', 'BFS']:
                st = self.stats[alg]
                steps = st['steps']
                successes = st['success']
                fails = st['failures']
                total = successes + fails
                
                if row == 'Steps Taken':
                    vals.append(str(steps))
                elif row == 'Food Eaten':
                    vals.append(str(st['food']))
                elif row == 'Avg Explored':
                    vals.append(f"{(st['total_nodes'] / steps):.1f}" if steps > 0 else "-")
                elif row == 'Avg Time':
                    vals.append(f"{(st['total_time'] / steps):.2f} ms" if steps > 0 else "-")
                elif row == 'Success Rate':
                    vals.append(f"{(successes / total * 100.0):.1f}%" if total > 0 else "-")
                    
            # Draw values
            a_val_surf = self.font_body_bold.render(vals[0], True, (56, 189, 248) if row == 'Avg Time' else (248, 250, 252))
            b_val_surf = self.font_body_bold.render(vals[1], True, (192, 132, 252) if row == 'Avg Explored' else (248, 250, 252))
            
            self.screen.blit(a_val_surf, (790, y_pos + 3))
            self.screen.blit(b_val_surf, (860, y_pos + 3))
            y_pos += 26
            
        # Draw bottom control buttons in Card 2
        for btn in self.control_buttons[2:]:
            btn.draw(self.screen, self.font_btn)

    def draw_right_sidebar(self):
        """
        Renders Card 3 (Explanation Panel) and Card 4 (Navigation Help).
        """
        # Card 3 Panel (Real-time Explanation Panel)
        c3_rect = pygame.Rect(960, 80, 280, 450)
        draw_rounded_panel(self.screen, c3_rect, (30, 41, 59), (71, 85, 105))
        
        c3_title = self.font_header.render("ALGORITHM EXPLANATION", True, (248, 250, 252))
        self.screen.blit(c3_title, (975, 95))
        
        # Display Current Algorithm
        alg_lbl = self.font_body_bold.render("CURRENT PATHFINDER:", True, (148, 163, 184))
        self.screen.blit(alg_lbl, (975, 125))
        alg_val = self.font_metric.render("A* (A-Star) Search" if self.current_algo == "A*" else "Breadth-First Search", True, (34, 197, 94))
        self.screen.blit(alg_val, (975, 142))
        
        # Separator line
        pygame.draw.line(self.screen, (71, 85, 105), (975, 175), (1225, 175), 1)
        
        # Dynamic Equation & Description Text block
        y_text = 190
        if self.current_algo == "A*":
            eq_title = self.font_body_bold.render("Evaluation Function Formula:", True, (148, 163, 184))
            self.screen.blit(eq_title, (975, y_text))
            
            eq_val = self.font_title.render("f(n) = g(n) + h(n)", True, (234, 179, 8))
            self.screen.blit(eq_val, (975, y_text + 15))
            
            desc1 = self.font_body.render("g(n) = Exact distance traveled from start", True, (248, 250, 252))
            desc2 = self.font_body.render("h(n) = Manhattan heuristic distance to food", True, (248, 250, 252))
            desc3 = self.font_body_bold.render("h(head) = |dx| + |dy|", True, (56, 189, 248))
            
            self.screen.blit(desc1, (975, y_text + 58))
            self.screen.blit(desc2, (975, y_text + 76))
            self.screen.blit(desc3, (975, y_text + 94))
            
            # Live heuristic values
            hx, hy = self.snake.get_head()
            fx, fy = self.food.position
            manhattan = abs(hx - fx) + abs(hy - fy)
            live_h = self.font_body_bold.render(f"Live Heuristic h(head) = {manhattan} cells", True, (34, 197, 94))
            self.screen.blit(live_h, (975, y_text + 115))
            
            y_paragraph = y_text + 140
        else:
            eq_title = self.font_body_bold.render("BFS Graph Traversal Logic:", True, (148, 163, 184))
            self.screen.blit(eq_title, (975, y_text))
            
            # Multi-line BFS explanation
            bfs_lines = [
                "Explores all neighboring nodes",
                "level-by-level uniformly.",
                "Uses a FIFO Queue data structure.",
                "Guarantees the shortest path",
                "on unweighted grid systems."
            ]
            for idx, line in enumerate(bfs_lines):
                clr = (56, 189, 248) if "Guarantees" in line else (248, 250, 252)
                self.screen.blit(self.font_body_bold.render(line, True, clr), (975, y_text + 20 + idx * 18))
                
            y_paragraph = y_text + 120
            
        # Draw explanation separator
        pygame.draw.line(self.screen, (71, 85, 105), (975, y_paragraph), (1225, y_paragraph), 1)
        
        # Comparative analytical paragraph
        p_y = y_paragraph + 10
        p_title = self.font_body_bold.render("Why A* beats BFS in speed:", True, (148, 163, 184))
        self.screen.blit(p_title, (975, p_y))
        
        p_lines = [
            "BFS expands blind concentric waves,",
            "exploring almost the entire grid.",
            "A* uses Manhattan heuristic distance",
            "to guide and focus its search frontier",
            "as a directed beam toward the food,",
            "exploring up to 90% fewer nodes!"
        ]
        for idx, line in enumerate(p_lines):
            self.screen.blit(self.font_body.render(line, True, (148, 163, 184)), (975, p_y + 18 + idx * 15))
            
        # Draw live decision log at card bottom
        dec_y = p_y + 115
        pygame.draw.line(self.screen, (71, 85, 105), (975, dec_y), (1225, dec_y), 1)
        
        # Display current AI decision state
        dec_lbl = self.font_body_bold.render("CURRENT DECISION:", True, (148, 163, 184))
        self.screen.blit(dec_lbl, (975, dec_y + 8))
        
        if self.visualizer_state == "ANIMATING":
            dec_val_str = "Animating search frontier..."
            dec_color = (192, 132, 252)
        elif self.visualizer_state == "SHOWING_PATH":
            dec_val_str = "Optimal path found! Moving..."
            dec_color = (234, 179, 8)
        elif "Survival" in self.search_mode_str:
            dec_val_str = "Tail-following safety mode!"
            dec_color = (251, 146, 60)
        elif self.ai_mode:
            dec_val_str = "Calculating A* shortest path..." if self.current_algo == "A*" else "Calculating BFS shortest path..."
            dec_color = (34, 197, 94)
        else:
            dec_val_str = "Waiting for human keyboard..."
            dec_color = (248, 250, 252)
            
        dec_val = self.font_body_bold.render(dec_val_str, True, dec_color)
        self.screen.blit(dec_val, (975, dec_y + 24))
        
        # Card 4 Panel (Help & Navigation Shortcuts)
        c4_rect = pygame.Rect(960, 545, 280, 135)
        draw_rounded_panel(self.screen, c4_rect, (30, 41, 59), (71, 85, 105))
        
        c4_title = self.font_header.render("PRESENTATION BINDINGS", True, (248, 250, 252))
        self.screen.blit(c4_title, (975, 555))
        
        help_binds = [
            ("Press H", "Toggle Educational Help Guide"),
            ("Press 1 / 2", "Switch A* / BFS Algorithm"),
            ("Press Q/W/E/R/T", "Change Search Speed"),
            ("Press F / S", "Step Frame-by-Frame")
        ]
        
        b_y = 578
        for key, desc in help_binds:
            k_surf = pygame.font.SysFont('Helvetica', 10, bold=True).render(key, True, (56, 189, 248))
            d_surf = self.font_body.render(desc, True, (148, 163, 184))
            
            pygame.draw.rect(self.screen, (21, 30, 47), (975, b_y - 2, 68, 16), border_radius=3)
            self.screen.blit(k_surf, (975 + 34 - k_surf.get_width()//2, b_y + 1))
            self.screen.blit(d_surf, (1055, b_y))
            b_y += 18

    def draw_help_window(self):
        """
        Renders a large modal overlay screen explaining search concepts.
        """
        # Dim background
        overlay = pygame.Surface((1280, 720), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 210))
        self.screen.blit(overlay, (0, 0))
        
        # Center Modal Container
        modal_rect = pygame.Rect(200, 80, 880, 560)
        draw_rounded_panel(self.screen, modal_rect, (30, 41, 59), (148, 163, 184), border_width=2, border_radius=8)
        
        # Modal Header Title
        title_surf = self.font_title.render("AI SEARCH ALGORITHM PRESENTATION GUIDE", True, (34, 197, 94))
        self.screen.blit(title_surf, (modal_rect.x + 440 - title_surf.get_width() // 2, modal_rect.y + 25))
        
        # Subtitle
        sub_font = pygame.font.SysFont('Helvetica', 15)
        sub_surf = sub_font.render("Press 'H' or Click Anywhere to Close this Guide", True, (148, 163, 184))
        self.screen.blit(sub_surf, (modal_rect.x + 440 - sub_surf.get_width() // 2, modal_rect.y + 65))
        
        # Column 1: BFS
        bfs_x = modal_rect.x + 40
        y_col = modal_rect.y + 105
        
        pygame.draw.rect(self.screen, (21, 30, 47), (bfs_x - 10, y_col - 5, 380, 24), border_radius=4)
        self.screen.blit(self.font_header.render("BREADTH-FIRST SEARCH (BFS)", True, (56, 189, 248)), (bfs_x, y_col))
        
        bfs_guide = [
            ("Core Concept:", "Uninformed (blind) traversal exploring level-by-level."),
            ("Data Structure:", "Uses a First-In-First-Out Queue (FIFO)."),
            ("Frontier Shape:", "Expands outwards uniformly as a circular wave."),
            ("Optimality:", "Guarantees shortest step count in unweighted grids."),
            ("Time Complexity:", "O(V + E) - where V is cells and E is adjacent moves."),
            ("Memory usage:", "High - stores all frontier states at current depth.")
        ]
        
        by = y_col + 35
        for lbl, val in bfs_guide:
            self.screen.blit(self.font_body_bold.render(lbl, True, (148, 163, 184)), (bfs_x, by))
            self.screen.blit(self.font_body.render(val, True, (248, 250, 252)), (bfs_x, by + 16))
            by += 38
            
        # Column 2: A* Search
        astar_x = modal_rect.x + 460
        pygame.draw.rect(self.screen, (21, 30, 47), (astar_x - 10, y_col - 5, 380, 24), border_radius=4)
        self.screen.blit(self.font_header.render("A* (A-STAR) PATHFINDER", True, (34, 197, 94)), (astar_x, y_col))
        
        astar_guide = [
            ("Core Concept:", "Informed traversal using heuristics to optimize path cost."),
            ("Evaluation function:", "f(n) = g(n) + h(n)"),
            ("g(n) / h(n):", "g(n) = distance traveled; h(n) = Manhattan heuristic."),
            ("Frontier Shape:", "Focused directed beam directly toward the goal."),
            ("Optimality:", "Guaranteed optimal if heuristic h(n) is admissible."),
            ("Memory & Speed:", "Extremely efficient - explores up to 90% fewer nodes.")
        ]
        
        ay = y_col + 35
        for lbl, val in astar_guide:
            self.screen.blit(self.font_body_bold.render(lbl, True, (148, 163, 184)), (astar_x, ay))
            # Highlight f(n) formula
            clr = (234, 179, 8) if "f(n)" in val else (248, 250, 252)
            self.screen.blit(self.font_body.render(val, True, clr), (astar_x, ay + 16))
            ay += 38
            
        # Separator Line
        pygame.draw.line(self.screen, (71, 85, 105), (modal_rect.x + 40, modal_rect.y + 360), (modal_rect.x + 840, modal_rect.y + 360), 1)
        
        # Summary Analysis block
        sum_y = modal_rect.y + 375
        self.screen.blit(self.font_header.render("KEY EXPERIMENTAL DIFFERENCES & OBSERVATIONS", True, (248, 250, 252)), (modal_rect.x + 40, sum_y))
        
        differences = [
            "1. Search Visualization: BFS explores cell-by-cell in a circular mesh sweep. A* moves directly towards food.",
            "2. Node Explored Overhead: On average, BFS checks 5x to 10x more nodes than A* before completing a path.",
            "3. Admissibility: Manhattan distance is admissible because it never overestimates the true distance on empty grids.",
            "4. Survival Fallback: When trapped by the snake's body, the AI loops its tail (tail-following) to survive safely."
        ]
        for idx, line in enumerate(differences):
            self.screen.blit(self.font_body_bold.render(line, True, (148, 163, 184)), (modal_rect.x + 40, sum_y + 25 + idx * 20))
            
        # Draw Close Button
        close_btn = UIButton(modal_rect.x + 440 - 75, modal_rect.y + 505, 150, 30, "Close Help Guide", "close_help")
        close_btn.draw(self.screen, self.font_btn)

    def draw_legend(self):
        """
        Renders a color key legend below the grid.
        """
        legend_rect = pygame.Rect(40, 690, 600, 25)
        # Legend items
        items = [
            ((34, 197, 94), "Snake Head (Start)"),
            ((20, 184, 166), "Snake Body"),
            ((239, 68, 68), "Food Apple (Goal)"),
            ((14, 165, 233), "Explored nodes"),
            ((234, 179, 8), "Optimal Path")
        ]
        
        x_pos = 45
        for color, lbl in items:
            if lbl == "Food Apple (Goal)":
                pygame.draw.circle(self.screen, color, (x_pos + 6, legend_rect.y + 8), 5)
            elif lbl == "Optimal Path":
                pygame.draw.line(self.screen, color, (x_pos, legend_rect.y + 8), (x_pos + 12, legend_rect.y + 8), 3)
            else:
                pygame.draw.rect(self.screen, color, (x_pos, legend_rect.y + 4, 12, 12), border_radius=2)
                
            lbl_surf = pygame.font.SysFont('Helvetica', 11).render(lbl, True, (148, 163, 184))
            self.screen.blit(lbl_surf, (x_pos + 20, legend_rect.y + 4))
            x_pos += 120

    def run(self):
        while self.running:
            self.handle_events()
            self.screen.fill((15, 23, 42))

            # ── MENU / SETTINGS / CONFIRM are full-screen views ─────────────
            if self.state == "MENU":
                self.draw_main_menu()

            elif self.state == "SETTINGS":
                self.draw_settings_menu()

            elif self.state == "CONFIRM_MENU":
                # Show a dimmed snapshot of previous game underneath
                self.draw_grid()
                self.draw_left_sidebar()
                self.draw_right_sidebar()
                # Dim overlay
                dim = pygame.Surface((1280, 720), pygame.SRCALPHA)
                dim.fill((0, 0, 0, 160))
                self.screen.blit(dim, (0, 0))
                self.draw_confirm_menu()

            # ── IN-GAME VIEWS ────────────────────────────────────────────────
            else:
                # Always update simulation only when PLAYING
                self.update()

                # Top Banner
                title_surf = self.font_header.render(
                    "AI PATHFINDING SEARCH FRONTIER LABORATORY", True, (248, 250, 252))
                self.screen.blit(title_surf, (40, 15))
                sub_surf = pygame.font.SysFont('Helvetica', 13).render(
                    "A presentation visualizer to compare Breadth-First and A* heuristic-driven search",
                    True, (148, 163, 184))
                self.screen.blit(sub_surf, (40, 36))

                # Help button
                help_btn = UIButton(1140, 15, 100, 30, "Presentation Guide", "guide")
                help_btn.hover = help_btn.rect.collidepoint(pygame.mouse.get_pos())
                help_btn.draw(self.screen, self.font_btn)

                # Board, legend, sidebars
                self.draw_grid()
                self.draw_legend()
                self.draw_left_sidebar()
                self.draw_right_sidebar()

                # Layer pause / game-over overlay ON TOP of board
                if self.state == "PAUSED":
                    self.draw_pause_menu()
                elif self.state == "GAME_OVER":
                    self.draw_game_over_menu()

                # Help modal (topmost)
                if self.show_help:
                    self.draw_help_window()

            pygame.display.flip()
            self.clock.tick(120)
            
        pygame.quit()
        sys.exit()


# ==========================================
# 8. EXECUTION ENTRY POINT
# ==========================================
if __name__ == "__main__":
    game = Game()
    game.run()
