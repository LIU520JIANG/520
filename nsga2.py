#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
nsga2.py - NSGA-II 多目标进化算法 + 超特征个体
"""
import random
import copy
import numpy as np

from seizure_config import (STANDARD_ELECTRODES, POP_SIZE, N_GENERATIONS,
                             CROSSOVER_RATE, MUTATION_RATE)


# ========== 超特征个体 ==========
class HyperFeatureIndividual:
    """
    13基因编码：
      每个超特征 = [电极idx, 窗口长度idx, 窗口延迟idx, 特征组idx]  × 5
      + 预发作阈值idx × 1
    """
    WINDOW_LENGTHS  = [10, 20, 30, 40]         # 秒
    WINDOW_DELAYS   = [0, 5, 10, 15]           # 秒
    PREICTAL_TIMES  = [30, 35, 40, 45, 50, 55, 60]  # 分钟

    def __init__(self, n_hyper_features=5):
        self.n_hyper_features = n_hyper_features
        self.hyper_features   = [
            {
                'electrode_idx':     random.randint(0, len(STANDARD_ELECTRODES) - 1),
                'window_length_idx': random.randint(0, 3),
                'window_delay_idx':  random.randint(0, 3),
                'feature_group_idx': random.randint(0, 7),
            }
            for _ in range(n_hyper_features)
        ]
        self.preictal_threshold_idx = random.randint(0, 6)
        self.fitness            = np.zeros(3)
        self.rank               = 0
        self.crowding_distance  = 0.0

    def decode(self):
        decoded = [
            {
                'electrode':     STANDARD_ELECTRODES[hf['electrode_idx']],
                'window_length': self.WINDOW_LENGTHS[hf['window_length_idx']],
                'window_delay':  self.WINDOW_DELAYS[hf['window_delay_idx']],
                'feature_group': hf['feature_group_idx'],
            }
            for hf in self.hyper_features
        ]
        return {
            'hyper_features':   decoded,
            'preictal_threshold': self.PREICTAL_TIMES[self.preictal_threshold_idx],
        }

    def mutate(self, mutation_rate=MUTATION_RATE):
        for hf in self.hyper_features:
            if random.random() < mutation_rate:
                hf['electrode_idx']     = random.randint(0, len(STANDARD_ELECTRODES) - 1)
            if random.random() < mutation_rate:
                hf['window_length_idx'] = random.randint(0, 3)
            if random.random() < mutation_rate:
                hf['window_delay_idx']  = random.randint(0, 3)
            if random.random() < mutation_rate:
                hf['feature_group_idx'] = random.randint(0, 7)
        if random.random() < mutation_rate:
            self.preictal_threshold_idx = random.randint(0, 6)

    def crossover(self, other):
        child1, child2 = copy.deepcopy(self), copy.deepcopy(other)
        for i in range(self.n_hyper_features):
            if random.random() < 0.5:
                child1.hyper_features[i], child2.hyper_features[i] = \
                    child2.hyper_features[i], child1.hyper_features[i]
        if random.random() < 0.5:
            child1.preictal_threshold_idx, child2.preictal_threshold_idx = \
                child2.preictal_threshold_idx, child1.preictal_threshold_idx
        return child1, child2


# ========== NSGA-II 优化器 ==========
class NSGA2Optimizer:
    """标准NSGA-II，三目标最小化：(1-sens, 1-spec, 1-comfort)"""

    def __init__(self, pop_size=POP_SIZE, n_generations=N_GENERATIONS,
                 crossover_rate=CROSSOVER_RATE, mutation_rate=MUTATION_RATE,
                 n_hyper_features=5):
        self.pop_size       = pop_size
        self.n_generations  = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate  = mutation_rate
        self.n_hyper_features = n_hyper_features

    # ---- 支配关系 ----
    def _dominates(self, a, b):
        return (all(x <= y for x, y in zip(a, b)) and
                any(x < y  for x, y in zip(a, b)))

    # ---- 非支配排序 ----
    def _non_dominated_sort(self, pop):
        n = len(pop)
        dom_count = np.zeros(n, dtype=int)
        dom_set   = [set() for _ in range(n)]
        fronts    = [[]]

        for i in range(n):
            for j in range(i+1, n):
                if self._dominates(pop[i].fitness, pop[j].fitness):
                    dom_set[i].add(j); dom_count[j] += 1
                elif self._dominates(pop[j].fitness, pop[i].fitness):
                    dom_set[j].add(i); dom_count[i] += 1
            if dom_count[i] == 0:
                fronts[0].append(i); pop[i].rank = 0

        i = 0
        while fronts[i]:
            nxt = []
            for p in fronts[i]:
                for q in dom_set[p]:
                    dom_count[q] -= 1
                    if dom_count[q] == 0:
                        nxt.append(q); pop[q].rank = i + 1
            i += 1
            fronts.append(nxt)
        return fronts[:-1]

    # ---- 拥挤距离 ----
    def _crowding_distance(self, front_idx, pop):
        if len(front_idx) <= 2:
            return [float('inf')] * len(front_idx)
        dists = np.zeros(len(front_idx))
        objs  = np.array([pop[i].fitness for i in front_idx])
        for m in range(3):
            order = np.argsort(objs[:, m])
            dists[order[0]] = dists[order[-1]] = float('inf')
            rng = objs[order[-1], m] - objs[order[0], m]
            if rng > 1e-10:
                for k in range(1, len(front_idx)-1):
                    dists[order[k]] += (objs[order[k+1], m] - objs[order[k-1], m]) / rng
        return dists.tolist()

    # ---- 锦标赛选择 ----
    def _select(self, pop, fronts, crowding):
        cands = random.sample(range(len(pop)), min(3, len(pop)))

        def rank_of(idx):
            for r, f in enumerate(fronts):
                if idx in f: return r
            return float('inf')

        def crowd_of(idx):
            for r, f in enumerate(fronts):
                if idx in f:
                    return crowding[r][f.index(idx)]
            return 0

        return min(cands, key=lambda i: (rank_of(i), -crowd_of(i)))

    # ---- 主进化循环 ----
    def evolve(self, fitness_func):
        pop = [HyperFeatureIndividual(n_hyper_features=self.n_hyper_features) for _ in range(self.pop_size)]
        for ind in pop:
            ind.fitness = np.array(fitness_func(ind))

        history = {'sens': [], 'spec': [], 'comf': [], 'front_size': []}

        for gen in range(self.n_generations):
            fronts   = self._non_dominated_sort(pop)
            crowding = [self._crowding_distance(f, pop) for f in fronts]
            for r, f in enumerate(fronts):
                for k, idx in enumerate(f):
                    pop[idx].crowding_distance = crowding[r][k]

            # 生成子代
            offspring = []
            while len(offspring) < self.pop_size:
                p1 = pop[self._select(pop, fronts, crowding)]
                p2 = pop[self._select(pop, fronts, crowding)]
                c1, c2 = (p1.crossover(p2) if random.random() < self.crossover_rate
                          else (copy.deepcopy(p1), copy.deepcopy(p2)))
                c1.mutate(self.mutation_rate); c2.mutate(self.mutation_rate)
                c1.fitness = np.array(fitness_func(c1))
                c2.fitness = np.array(fitness_func(c2))
                offspring.extend([c1, c2])

            # 选优
            combined  = pop + offspring[:self.pop_size]
            fronts2   = self._non_dominated_sort(combined)
            new_pop   = []
            for f in fronts2:
                if len(new_pop) + len(f) <= self.pop_size:
                    new_pop.extend([combined[i] for i in f])
                else:
                    cd = self._crowding_distance(f, combined)
                    rem = self.pop_size - len(new_pop)
                    for _, idx in sorted(zip(cd, f), reverse=True)[:rem]:
                        new_pop.append(combined[idx])
                    break
            pop = new_pop

            # 记录历史
            if fronts2:
                objs = [combined[i].fitness for i in fronts2[0]]
                history['sens'].append(np.mean([1 - o[0] for o in objs]))
                history['spec'].append(np.mean([1 - o[1] for o in objs]))
                history['comf'].append(np.mean([1 - o[2] for o in objs]))
                history['front_size'].append(len(fronts2[0]))

            if (gen + 1) % 10 == 0:
                print(f"    Gen {gen+1}/{self.n_generations}, Pareto: {len(fronts2[0])}")

        final_fronts = self._non_dominated_sort(pop)
        pareto_front = [pop[i] for i in final_fronts[0]]
        return pareto_front, history
