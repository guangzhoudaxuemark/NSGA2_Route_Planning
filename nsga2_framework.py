import random
import math
import os
import json
import pandas as pd
import subprocess


class Problem:
    """问题定义基类，子类需实现 evaluate 方法"""

    def __init__(self, num_vars, num_objs, bounds):
        self.num_vars = num_vars
        self.num_objs = num_objs
        self.bounds = bounds

    def evaluate(self, x):
        raise NotImplementedError("必须实现 evaluate 方法")


class Individual:
    """个体: 决策变量 + 目标值 + 排序等级 + 拥挤度"""

    def __init__(self, x):
        self.x = x
        self.objs = None
        self.rank = None
        self.crowding_distance = 0.0
        self.domination_count = 0
        self.dominated_solutions = []


class NSGA2:
    """NSGA-II 算法主框架"""

    def __init__(self, problem, pop_size=100, max_gen=200, pc=0.9, pm=None):
        self.problem = problem
        self.pop_size = pop_size
        self.max_gen = max_gen
        self.pc = pc
        self.pm = pm if pm is not None else 1.0 / problem.num_vars

    def init_population(self):
        pop = []
        for _ in range(self.pop_size):
            x = [random.uniform(b[0], b[1]) for b in self.problem.bounds]
            ind = Individual(x)
            ind.objs = self.problem.evaluate(x)
            pop.append(ind)
        return pop

    def fast_non_dominated_sort(self, pop):
        fronts = [[]]
        for p in pop:
            p.domination_count = 0
            p.dominated_solutions = []
            for q in pop:
                if self.dominates(p, q):
                    p.dominated_solutions.append(q)
                elif self.dominates(q, p):
                    p.domination_count += 1
            if p.domination_count == 0:
                p.rank = 0
                fronts[0].append(p)

        i = 0
        while fronts[i]:
            next_front = []
            for p in fronts[i]:
                for q in p.dominated_solutions:
                    q.domination_count -= 1
                    if q.domination_count == 0:
                        q.rank = i + 1
                        next_front.append(q)
            i += 1
            fronts.append(next_front)
        return fronts[:-1]

    def dominates(self, p, q):
        """p 支配 q 当且仅当: 所有目标 p<=q 且至少一个 p<q"""
        return all(pi <= qi for pi, qi in zip(p.objs, q.objs)) and any(
            pi < qi for pi, qi in zip(p.objs, q.objs)
        )

    def calculate_crowding_distance(self, front):
        n = len(front)
        if n == 0:
            return
        for ind in front:
            ind.crowding_distance = 0.0

        for i in range(self.problem.num_objs):
            front.sort(key=lambda ind: ind.objs[i])
            front[0].crowding_distance = front[-1].crowding_distance = float("inf")
            f_min, f_max = front[0].objs[i], front[-1].objs[i]
            if f_max == f_min:
                continue
            for j in range(1, n - 1):
                front[j].crowding_distance += (
                    front[j + 1].objs[i] - front[j - 1].objs[i]
                ) / (f_max - f_min)

    def tournament_selection(self, pop):
        p1, p2 = random.sample(pop, 2)
        if (p1.rank, -p1.crowding_distance) <= (p2.rank, -p2.crowding_distance):
            return p1
        return p2

    def crossover(self, parent1, parent2):
        if random.random() < self.pc:
            a = random.random()
            c1x = [a * v1 + (1 - a) * v2 for v1, v2 in zip(parent1.x, parent2.x)]
            c2x = [(1 - a) * v1 + a * v2 for v1, v2 in zip(parent1.x, parent2.x)]
        else:
            c1x, c2x = parent1.x[:], parent2.x[:]
        clamp = lambda x, b: max(min(x, b[1]), b[0])
        c1x = [clamp(x, b) for x, b in zip(c1x, self.problem.bounds)]
        c2x = [clamp(x, b) for x, b in zip(c2x, self.problem.bounds)]
        return Individual(c1x), Individual(c2x)

    def mutate(self, ind):
        for i in range(self.problem.num_vars):
            if random.random() < self.pm:
                lo, hi = self.problem.bounds[i]
                ind.x[i] = random.uniform(lo, hi)

    def create_offspring(self, pop):
        offspring = []
        while len(offspring) < self.pop_size:
            p1, p2 = self.tournament_selection(pop), self.tournament_selection(pop)
            c1, c2 = self.crossover(p1, p2)
            self.mutate(c1)
            self.mutate(c2)
            c1.objs = self.problem.evaluate(c1.x)
            c2.objs = self.problem.evaluate(c2.x)
            offspring.extend([c1, c2])
        return offspring[: self.pop_size]

    def run(self):
        pop = self.init_population()
        fronts = self.fast_non_dominated_sort(pop)
        for front in fronts:
            self.calculate_crowding_distance(front)

        for gen in range(self.max_gen):
            offspring = self.create_offspring(pop)
            combined = pop + offspring
            fronts = self.fast_non_dominated_sort(combined)

            new_pop, fi = [], 0
            while fi < len(fronts) and len(new_pop) + len(fronts[fi]) <= self.pop_size:
                self.calculate_crowding_distance(fronts[fi])
                new_pop.extend(fronts[fi])
                fi += 1

            if len(new_pop) < self.pop_size and fi < len(fronts):
                self.calculate_crowding_distance(fronts[fi])
                fronts[fi].sort(key=lambda x: x.crowding_distance, reverse=True)
                new_pop.extend(fronts[fi][: self.pop_size - len(new_pop)])

            pop = new_pop
            if (gen + 1) % 10 == 0 or gen == 0:
                print(f"Generation {gen + 1}/{self.max_gen} completed.")

        return self.fast_non_dominated_sort(pop)[0], pop


# --------------- 工具函数 ---------------


def _geo_distance(coord1, coord2):
    """两个 '经度,纬度' 坐标的欧氏近似距离"""
    lng1, lat1 = map(float, coord1.split(","))
    lng2, lat2 = map(float, coord2.split(","))
    return math.hypot(lng1 - lng2, lat1 - lat2)


# =======================================
# 极端降雨路径规划 (深圳南山区)
# =======================================

print("正在检查是否有实时爬虫脚本...")
script_dir = os.path.dirname(os.path.abspath(__file__))
clear_py_path = os.path.join(script_dir, "clear.py")

if os.path.exists(clear_py_path):
    print("找到 clear.py，正在获取实时水务数据...")
    try:
        subprocess.run(["python", clear_py_path], check=True)
        print("实时数据抓取完成！\n")
    except subprocess.CalledProcessError as e:
        print(f"爬虫脚本运行报错: {e}")
        print("将尝试使用现有的本地缓存数据...\n")
else:
    print(
        "未检测到 clear.py，跳过实时数据抓取 (请将其拷至 d:\\py 目录下以启用此功能)。"
    )
    print("将使用现有的本地缓存数据...\n")

print("正在初始化南山区路径规划模型...")

# 数据模块 1: 路网节点
if os.path.exists("nanshan_nodes.csv"):
    df = pd.read_csv("nanshan_nodes.csv")
    candidate_waypoints = [
        {"name": r["name"], "location": f"{r['lng']},{r['lat']}"}
        for _, r in df.iterrows()
    ]
    print(f"成功加载路网节点，共 {len(candidate_waypoints)} 个。")
else:
    print("未找到 nanshan_nodes.csv，使用默认模拟节点。")
    candidate_waypoints = [
        {"name": "深圳大学(北门)", "location": "113.936666,22.541334"},
        {"name": "科技园(腾讯大厦)", "location": "113.934528,22.540502"},
        {"name": "世界之窗", "location": "113.973129,22.534832"},
        {"name": "欢乐海岸", "location": "113.991206,22.524458"},
        {"name": "后海(海岸城)", "location": "113.936551,22.517375"},
        {"name": "高新园地铁站", "location": "113.952932,22.539327"},
    ]

# 数据模块 2: 积水点
if os.path.exists("nanshan_water.json"):
    with open("nanshan_water.json", "r", encoding="utf-8") as f:
        raw_water = json.load(f)
        # 兼容旧格式，若为纯字符串则默认水深极大
        waterlogging_points = [
            {"location": wp, "depth": 9999} if isinstance(wp, str) else wp
            for wp in raw_water
        ]
    print(f"成功加载积水点，共 {len(waterlogging_points)} 个。")
else:
    print("未找到 nanshan_water.json，使用默认模拟积水点。")
    waterlogging_points = [
        {"location": "113.934000,22.540000", "depth": 400},
        {"location": "113.973000,22.534000", "depth": 200},
    ]

# 数据模块 3: 路段通行时间
road_time_dict = {}
if os.path.exists("road_times.csv"):
    df = pd.read_csv("road_times.csv")
    road_time_dict = {
        f"{r['origin']}-{r['destination']}": float(r["travel_time"])
        for _, r in df.iterrows()
    }
    print("成功加载路段通行时间。")
else:
    print("未找到 road_times.csv，路段时间将使用距离模拟。")


# =======================================
# 路径优化问题定义
# =======================================


class EVRoutingProblem(Problem):
    def __init__(
        self,
        candidates,
        waterlogging_pts,
        road_times,
        start_point,
        end_point,
        vehicle_wading_threshold=300,
    ):
        self.candidates = candidates
        self.waterlogging_points = waterlogging_pts
        self.road_time_dict = road_times
        self.vehicle_wading_threshold = vehicle_wading_threshold  # 车辆最大涉水深度(mm)
        self.start_point = start_point
        self.end_point = end_point
        max_idx = len(candidates) - 1
        super().__init__(num_vars=3, num_objs=2, bounds=[(0, max_idx)] * 3)

    def _get_road_section_time(self, origin, destination):
        """查找路段耗时，缺失则用直线距离估算"""
        key = f"{origin}-{destination}"
        return self.road_time_dict.get(key, _geo_distance(origin, destination) * 100000)

    def _calculate_danger_score(self, point):
        """
        计算途经点的积水危险度：
        - 若涉水阈值 < 水深：危险度为正无穷（禁止通行）
        - 若 0 <= 阈值 - 水深 < 50mm：有风险，扣除风险分
        - 若 阈值 - 水深 >= 50mm：远大于水深，视为安全（0分）
        """
        danger = 0
        for wp in self.waterlogging_points:
            dist = _geo_distance(point, wp["location"])
            if dist < 0.02:  # 判断是否进入该积水点的影响范围
                depth = wp.get("depth", 0)

                margin = self.vehicle_wading_threshold - depth

                if margin < 0:
                    # 车辆无法通过
                    danger += 9999999
                elif margin < 50:
                    # 缓冲区风险：虽然能过，但只高出不到 5 厘米 (50mm)
                    # 高出的越少，风险越大
                    danger += (50 - margin) * 10
                else:
                    # 阈值远大于水深，安全
                    danger += 0
        return danger

    def evaluate(self, var_list):
        indices = [int(v) for v in var_list]
        if len(set(indices)) < len(indices):
            return [9999999, 9999999]

        waypoints = [self.candidates[i]["location"] for i in indices]
        route = [self.start_point] + waypoints + [self.end_point]

        total_time = 0
        total_danger = 0

        # 总的危险分是各个路段的危险分之和，通行时间同理
        for i in range(len(route) - 1):
            origin = route[i]
            dest = route[i + 1]

            # 该路段的基础时间
            sec_time = self._get_road_section_time(origin, dest)
            # 以驶入的端点作为该路段的涉水危险评估点
            sec_danger = self._calculate_danger_score(dest)

            if sec_danger >= 9999999:
                total_danger += 9999999
                total_time += sec_time
            else:
                total_danger += sec_danger
                # 针对该具体路段进行“次生拥堵”计算
                # 路段越安全，去挤的人越多，该段耗时惩罚越重
                if sec_danger < 500:
                    congestion_factor = 1.0 + 0.5 * ((500 - sec_danger) / 500.0)
                    sec_time *= congestion_factor

                total_time += sec_time

        # 如果整条路线包含任何绝对无法通过的路段，直接返回极大惩罚
        if total_danger >= 9999999:
            return [9999999, 9999999]

        return [total_time, total_danger]


# =======================================
# 启动
# =======================================

print("\n=== 配置路线参数 ===")


def get_point_coordinate(prompt_msg, default_name, default_coord):
    while True:
        user_input = input(f"{prompt_msg} [直接回车默认 {default_name}]: ").strip()
        if not user_input:
            print(f"-> 使用默认: {default_name}")
            return default_coord, default_name

        matched = [wp for wp in candidate_waypoints if user_input in wp["name"]]
        if len(matched) == 1:
            print(f"-> 成功匹配: {matched[0]['name']}")
            return matched[0]["location"], matched[0]["name"]
        elif len(matched) > 1:
            print("找到多个匹配地点，请更精确地输入:")
            for wp in matched:
                print(f"   - {wp['name']}")
        else:
            print("未在路网节点中找到该地点，请重新输入或直接回车使用默认值。")


start_coord, start_name = get_point_coordinate(
    "请输入起点名称", "前海", "113.921680,22.535180"
)
end_coord, end_name = get_point_coordinate(
    "请输入终点名称", "华侨城", "113.991195,22.533516"
)

# 动态输入车辆涉水阈值
while True:
    try:
        user_input = input(
            "请输入当前车辆的涉水阈值(mm) [例如轿车250, SUV350，直接回车默认300]: "
        )
        if not user_input.strip():
            VEHICLE_THRESHOLD = 300
        else:
            VEHICLE_THRESHOLD = int(user_input)
        break
    except ValueError:
        print("输入无效，请输入一个整数。")

print(f"-> 成功设置车辆涉水阈值: {VEHICLE_THRESHOLD} mm")

# 过滤掉已选的起终点，防止它们被算法选为中间途经点
filtered_candidates = [
    wp for wp in candidate_waypoints if wp["location"] not in (start_coord, end_coord)
]

print("\n开始执行多目标优化 (NSGA-II)...")

problem = EVRoutingProblem(
    filtered_candidates,
    waterlogging_points,
    road_time_dict,
    start_point=start_coord,
    end_point=end_coord,
    vehicle_wading_threshold=VEHICLE_THRESHOLD,
)
nsga2 = NSGA2(problem=problem, pop_size=100, max_gen=300, pc=0.9, pm=1.0 / 3)
pareto_front, _ = nsga2.run()

print("\n优化完成! 推荐以下兼顾 [时间] 与 [安全] 的路线方案供您选择:")

# 过滤掉无法通行的绝境路线，并去重
valid_routes = []
seen = set()
for ind in pareto_front:
    if ind.objs[0] >= 9999999:
        continue
    indices = tuple(int(v) for v in ind.x)
    if indices in seen:
        continue
    seen.add(indices)
    valid_routes.append((indices, ind.objs[0], ind.objs[1]))

if not valid_routes:
    print("抱歉，当前积水过于严重，根据您的车辆涉水能力，未找到任何可安全通行的路线！")
else:
    # 按耗时从小到大排序 (即：耗时最短的排前面，但通常危险度较高；最后面的是最安全的)
    valid_routes.sort(key=lambda r: r[1])

    for i, (indices, t, d) in enumerate(valid_routes):
        # 智能打标签
        if len(valid_routes) > 1:
            if i == 0:
                label = "【极速方案：通行最快，但可能需要强行涉浅水】"
            elif i == len(valid_routes) - 1:
                label = "【最安全方案：风险最低，但绕远或拥堵耗时最长】"
            else:
                label = "【折中方案：兼顾通行效率与涉水安全】"
        else:
            label = "【唯一可行方案】"

        names = [filtered_candidates[idx]["name"] for idx in indices]
        print(f"方案 {i+1} {label}")
        print(
            f"  路线: [{start_name}] -> {' -> '.join(f'[{n}]' for n in names)} -> [{end_name}]"
        )
        print(f"  预估耗时: {t:.1f} 秒  |  涉水危险分: {d:.1f} 分\n")
