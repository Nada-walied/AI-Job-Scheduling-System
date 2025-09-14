# GA
import random
import matplotlib.pyplot as plt
from collections import defaultdict
import numpy as np
from statistics import mean, stdev


class JobSchedulerGA:
    def __init__(self):
        self.jobs = []
        self.resources = []
        self.resource_capacities = {}
        self.job_dependencies = {}
        self.performance = {'generation': [], 'makespan': [], 'diversity': []}

    def check_circular_dependencies(self):
        """Check for circular dependencies using depth-first search"""
        visited = set()
        path = set()

        def has_cycle(job_id):
            if job_id in path:
                return True
            if job_id in visited:
                return False

            visited.add(job_id)
            path.add(job_id)

            for neighbor in self.job_dependencies.get(job_id, []):
                if has_cycle(neighbor):
                    return True

            path.remove(job_id)
            return False

        for job_id in self.job_dependencies:
            if has_cycle(job_id):
                return True
        return False

    def get_user_input(self):
        print("=== Job Scheduling Problem Input ===")
        num_jobs = int(input("Enter number of jobs: "))
        num_resources = int(input("Enter number of resources: "))

        if num_jobs <= 0 or num_resources <= 0:
            raise ValueError("Number of jobs/resources must be positive integers.")

        self.resources = [f"R{i}" for i in range(1, num_resources + 1)]
        for resource in self.resources:
            capacity = int(input(f"Enter capacity for {resource}: "))
            if capacity <= 0:
                raise ValueError(f"Resources capacities must be positive integers.")
            self.resource_capacities[resource] = capacity

        for job_id in range(1, num_jobs + 1):
            duration = int(input(f"Enter duration for Job {job_id}: "))
            if duration <= 0:
                raise ValueError(f"Job {job_id} duration must be positive integers.")
            deps = input(f"Enter dependencies for Job {job_id} (comma separated or leave empty): ")
            dependencies = [int(d) for d in deps.split(",")] if deps else []

            # Check if dependencies refer to existing jobs
            for dep in dependencies:
                if dep < 1 or dep > num_jobs:
                    raise ValueError(f"Job {job_id} depends on non-existent Job {dep}.")

            self.job_dependencies[job_id] = dependencies
            self.jobs.append((job_id, duration))

        if self.check_circular_dependencies():
            raise ValueError("Circular dependencies found in job definitions.")

    def validate_inputs(self):
        if all(job[1] == 0 for job in self.jobs):
            raise ValueError("There's nothing to schedule. All job durations are zero")

        total_work = sum(job[1] for job in self.jobs)
        total_capacity = sum(self.resource_capacities.values())

        if total_capacity < total_work:
            raise ValueError(
                f"Insufficient resources: Total work needed is {total_work} "
                f"but total resource capacity is only {total_capacity}")

    def calculate_distribution_targets(self, durations):
        avg_duration = mean(durations)
        std_duration = stdev(durations) if len(durations) > 1 else 0
        avg_capacity = mean(self.resource_capacities.values())
        base_target = 0.7 * avg_capacity
        variance_factor = min(1, std_duration / avg_duration) if avg_duration > 0 else 1
        return base_target * (1 + variance_factor * 0.2)

    def build_dependency_graph(self):
        graph = defaultdict(list)
        for job_id, deps in self.job_dependencies.items():
            for dep in deps:
                graph[dep].append(job_id)
        return graph

    def calculate_critical_paths(self, graph):
        critical_paths = {}
        visited = set()

        def dfs(job_id, path):
            if job_id in visited:
                return
            visited.add(job_id)
            current_path = path + [job_id]
            critical_paths[job_id] = current_path
            for neighbor in graph.get(job_id, []):
                dfs(neighbor, current_path)

        for job_id in self.job_dependencies.keys():
            if job_id not in visited:
                dfs(job_id, [])
        return critical_paths

    def select_best_resource(self, valid_resources, seg_duration, resource_loads, resource_segments,
                             target_utilization):
        resource_scores = []
        for r in valid_resources:
            current_util = resource_loads[r] / self.resource_capacities[r]
            projected_util = (resource_loads[r] + seg_duration) / self.resource_capacities[r]
            util_score = 1 - abs(projected_util - (target_utilization / self.resource_capacities[r]))
            diversity_score = 1 / (1 + len(resource_segments[r]))
            avg_load = mean(resource_loads.values())
            balance_score = 1 - (resource_loads[r] / avg_load) if avg_load > 0 else 1
            combined_score = (util_score * 0.5 + diversity_score * 0.2 + balance_score * 0.3)
            resource_scores.append(combined_score)
        return valid_resources[np.argmax(resource_scores)]

    def segment_jobs(self):
        segmented = []
        durations = [d for _, d in self.jobs]
        target_utilization = self.calculate_distribution_targets(durations)

        dependency_graph = self.build_dependency_graph()
        critical_paths = self.calculate_critical_paths(dependency_graph)
        job_priority = {job_id: len(path) for job_id, path in critical_paths.items()}

        sorted_jobs = sorted(self.jobs, key=lambda x: (-job_priority.get(x[0], 0), -x[1]))

        resource_loads = {r: 0 for r in self.resources}
        resource_segments = {r: [] for r in self.resources}

        for job_id, duration in sorted_jobs:
            avg_capacity = mean(self.resource_capacities.values())
            min_segment_size = 1 if duration < 3 else 2
            max_segments = min(duration // min_segment_size, 6)
            num_segments = max(1, min(max_segments, duration))

            if num_segments == 1:
                segments = [duration]
            else:
                base_segment = duration // num_segments
                remainder = duration % num_segments
                segments = [base_segment + (1 if i < remainder else 0) for i in range(num_segments)]

            job_segments = []
            for seg_id, seg_duration in enumerate(segments, 1):
                valid_resources = [r for r in self.resources
                                   if (self.resource_capacities[r] - resource_loads[r]) >= seg_duration]

                if not valid_resources:
                    raise ValueError(f"No resource has capacity for Job {job_id} Segment {seg_id}")

                best_resource = self.select_best_resource(
                    valid_resources, seg_duration, resource_loads,
                    resource_segments, target_utilization
                )

                job_segments.append((seg_id, seg_duration, best_resource))
                resource_loads[best_resource] += seg_duration
                resource_segments[best_resource].append((job_id, seg_id))

            segmented.append((job_id, job_segments))
        return segmented

    def initialize_population(self, segmented_jobs, size=50):
        population = []
        base_segments = []
        for job_id, segments in segmented_jobs:
            base_segments.extend([(job_id, *seg) for seg in segments])

        for _ in range(size):
            while True:
                job_order = list({seg[0] for seg in base_segments})
                random.shuffle(job_order)

                scheduled = set()
                valid_order = []
                remaining_jobs = job_order.copy()

                while remaining_jobs:
                    available = []
                    for job_id in remaining_jobs:
                        if all(dep in scheduled for dep in self.job_dependencies.get(job_id, [])):
                            available.append(job_id)

                    if not available:
                        break

                    selected = random.choice(available)
                    valid_order.append(selected)
                    scheduled.add(selected)
                    remaining_jobs.remove(selected)

                if len(valid_order) != len(job_order):
                    continue

                chromosome = []
                for job_id in valid_order:
                    job_segments = [seg for seg in base_segments if seg[0] == job_id]
                    job_segments.sort(key=lambda x: x[1])
                    chromosome.extend(job_segments)

                if self.is_valid(chromosome):
                    population.append((chromosome, self.fitness(chromosome)))
                    break
        return population

    def is_valid(self, chromosome):
        resource_usage = defaultdict(list)  # Track (start, end) times per resource
        completed_jobs = set()
        last_segments = {job_id: max(seg[1] for seg in chromosome if seg[0] == job_id)
                         for job_id in set(seg[0] for seg in chromosome)}

        job_segments = defaultdict(list)
        for seg in chromosome:
            job_id, seg_id = seg[0], seg[1]
            job_segments[job_id].append((seg_id, seg[2], seg[3]))  # (seg_id, duration, resource)

        # Check segments are in order (1, 2, 3...)
        for job_id, segments in job_segments.items():
            segments.sort(key=lambda x: x[0])
            if not all(seg[0] == i + 1 for i, seg in enumerate(segments)):
                return False

        # Check no overlapping segments for the same job
        segment_times = {}
        for job_id, seg_id, duration, resource in chromosome:
            # Check dependencies
            for dep in self.job_dependencies.get(job_id, []):
                if dep not in completed_jobs:
                    return False

            # Ensure previous segment of the same job is completed
            if seg_id > 1:
                prev_seg_end = segment_times.get((job_id, seg_id - 1), 0)
                if prev_seg_end == 0:
                    return False  # Previous segment not scheduled yet

            # Check resource availability
            resource_available = 0
            if resource_usage[resource]:
                resource_available = resource_usage[resource][-1][1]

            start = max(resource_available, segment_times.get((job_id, seg_id - 1), 0))
            end = start + duration

            # Check for resource overcommitment
            for (s, e) in resource_usage[resource]:
                if not (end <= s or start >= e):
                    return False  # Overlapping segments on the same resource

            resource_usage[resource].append((start, end))
            segment_times[(job_id, seg_id)] = end

            # Mark job as completed after its last segment
            if seg_id == last_segments[job_id]:
                completed_jobs.add(job_id)

        return True

    def fitness(self, chromosome):
        if not self.is_valid(chromosome):
            return float('inf')

        resource_timelines = defaultdict(list)
        job_completion = {}
        segment_times = {}

        # Group segments by job and sort them by seg_id
        job_segments = defaultdict(list)
        for job_id, seg_id, duration, resource in chromosome:
            job_segments[job_id].append((seg_id, duration, resource))

        for job_id, segments in job_segments.items():
            segments.sort(key=lambda x: x[0])  # Ensure segments are in order (1, 2, 3...)
            prev_end = 0

            # Check if dependencies are met
            dep_time = max(
                [segment_times.get((dep, seg), 0)
                 for dep in self.job_dependencies.get(job_id, [])
                 for seg in [s[0] for s in job_segments[dep]]],
                default=0
            )

            for seg_id, duration, resource in segments:
                resource_available = resource_timelines[resource][-1][1] if resource_timelines[resource] else 0
                start = max(dep_time, resource_available, prev_end)
                end = start + duration

                resource_timelines[resource].append((start, end))
                segment_times[(job_id, seg_id)] = end
                prev_end = end  # Next segment starts after this one ends

            job_completion[job_id] = prev_end  # Job completes after last segment

        makespan = max(job_completion.values()) if job_completion else 0
        utilizations = [sum(end - start for start, end in resource_timelines[r]) / self.resource_capacities[r]
                        for r in self.resources]
        avg_utilization = mean(utilizations)
        utilization_imbalance = stdev(utilizations) if len(utilizations) > 1 else 0

        return (
                makespan * 1.0 +
                makespan * utilization_imbalance * 0.3 +
                (0 if avg_utilization > 0.65 else (0.65 - avg_utilization) * makespan * 0.5)
        )

    def crossover(self, parent1, parent2):
        jobs1 = {job_id: [seg for seg in parent1 if seg[0] == job_id] for job_id in set(seg[0] for seg in parent1)}
        jobs2 = {job_id: [seg for seg in parent2 if seg[0] == job_id] for job_id in set(seg[0] for seg in parent2)}

        crossover_point = random.randint(1, len(jobs1) - 1)
        job_ids = sorted(jobs1.keys())

        child1, child2 = [], []
        for job_id in job_ids[:crossover_point]:
            segments1 = sorted(jobs1[job_id], key=lambda x: x[1])
            segments2 = sorted(jobs2[job_id], key=lambda x: x[1])
            child1.extend(segments1)
            child2.extend(segments2)
        for job_id in job_ids[crossover_point:]:
            segments1 = sorted(jobs1[job_id], key=lambda x: x[1])
            segments2 = sorted(jobs2[job_id], key=lambda x: x[1])
            child1.extend(segments2)
            child2.extend(segments1)

        return child1, child2

    def mutate(self, chromosome, rate=0.1):
        mutated = list(chromosome)

        if random.random() < rate:
            idx1, idx2 = random.sample(range(len(mutated)), 2)
            mutated[idx1], mutated[idx2] = mutated[idx2], mutated[idx1]

        if random.random() < rate:
            idx = random.randint(0, len(mutated) - 1)
            job_id, seg_id, duration, old_resource = mutated[idx]
            valid_resources = [r for r in self.resources
                               if r != old_resource and self.resource_capacities[r] >= duration]
            if valid_resources:
                new_resource = random.choice(valid_resources)
                mutated[idx] = (job_id, seg_id, duration, new_resource)

        if random.random() < rate and len(mutated) > 1:
            job_order = list({seg[0] for seg in mutated})
            random.shuffle(job_order)

            scheduled = set()
            new_chromosome = []
            for job_id in job_order:
                if all(dep in scheduled for dep in self.job_dependencies.get(job_id, [])):
                    job_segments = sorted([seg for seg in mutated if seg[0] == job_id], key=lambda x: x[1])
                    new_chromosome.extend(job_segments)
                    scheduled.add(job_id)

            if len(new_chromosome) == len(mutated):
                mutated = new_chromosome

        return mutated if self.is_valid(mutated) else chromosome

    def run_ga(self, generations=100, pop_size=50):
        self.validate_inputs()
        segmented_jobs = self.segment_jobs()
        population = self.initialize_population(segmented_jobs, pop_size)

        # Add elitism parameter (you can make this configurable)
        elitism_size = max(2, int(pop_size * 0.1))  # Keep top 10% or at least 2

        for gen in range(generations):
            # Sort population by fitness
            population = sorted([(chrom, self.fitness(chrom)) for chrom, _ in population],
                                key=lambda x: x[1])

            # Store performance metrics
            self.performance['generation'].append(gen)
            self.performance['makespan'].append(population[0][1])
            self.performance['diversity'].append(len({tuple(chrom) for chrom, _ in population}))

            # ELITISM: Preserve top individuals unchanged
            next_gen = population[:elitism_size]

            # Fill the rest of the population with offspring
            while len(next_gen) < pop_size:
                # Tournament selection from top 50% of population
                tournament = lambda: min(random.sample(population[:pop_size // 2],
                                                       min(5, pop_size // 4)),
                                         key=lambda x: x[1])
                p1, p2 = tournament(), tournament()
                c1, c2 = self.crossover(p1[0], p2[0])
                next_gen.append((self.mutate(c1), self.fitness(c1)))
                if len(next_gen) < pop_size:  # Ensure we don't exceed population size
                    next_gen.append((self.mutate(c2), self.fitness(c2)))

            population = next_gen

            if gen % 10 == 0:
                print(f"Gen {gen}: Best={population[0][1]:.2f}, Diversity={self.performance['diversity'][-1]}")

        return min(population, key=lambda x: x[1])

    def visualize_schedule(self, schedule):
        colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
            '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
        ]

        fig, ax = plt.subplots(figsize=(14, 6))
        resource_indices = {r: i for i, r in enumerate(self.resources)}
        resource_timelines = defaultdict(list)
        job_completion = {}
        segment_times = {}

        # Group segments by job and sort them by seg_id
        job_segments = defaultdict(list)
        for job_id, seg_id, duration, resource in schedule[0]:
            job_segments[job_id].append((seg_id, duration, resource))

        for job_id, segments in job_segments.items():
            segments.sort(key=lambda x: x[0])  # Ensure segments are in order (1, 2, 3...)
            prev_end = 0

            # Check if dependencies are met
            dep_time = max(
                [segment_times.get((dep, seg), 0)
                 for dep in self.job_dependencies.get(job_id, [])
                 for seg in [s[0] for s in job_segments[dep]]],
                default=0
            )

            for seg_id, duration, resource in segments:
                resource_available = resource_timelines[resource][-1][1] if resource_timelines[resource] else 0
                start = max(dep_time, resource_available, prev_end)
                end = start + duration

                resource_timelines[resource].append((start, end))
                segment_times[(job_id, seg_id)] = end
                prev_end = end  # Next segment starts after this one ends

                ax.barh(
                    resource_indices[resource],
                    end - start,
                    left=start,
                    color=colors[(job_id - 1) % len(colors)],
                    edgecolor='black',
                    linewidth=0.8,
                    height=0.6,
                    alpha=0.85
                )

                ax.text(
                    (start + end) / 2,
                    resource_indices[resource],
                    f"J{job_id}-{seg_id}",
                    ha='center',
                    va='center',
                    color='white',
                    fontsize=10,
                    fontweight='bold'
                )

            job_completion[job_id] = prev_end  # Job completes after last segment

        ax.set_yticks(range(len(self.resources)))
        ax.set_yticklabels(self.resources, fontsize=12)
        ax.set_xlabel("Time Units", fontsize=12)

        makespan = max(job_completion.values()) if job_completion else 0
        ax.set_title(f"Optimal Schedule (Makespan: {makespan})", fontsize=14, pad=20)

        ax.set_xlim(0, makespan + 1)
        ax.set_xticks(np.arange(0, makespan + 2, max(1, makespan // 10)))

        ax.grid(axis='x', linestyle='--', alpha=0.4, linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_visible(False)

        plt.tight_layout()

        print("\n=== Schedule Statistics ===")
        print(f"Makespan: {makespan} time units")
        print("Resource Utilization:")
        for resource in self.resources:
            usage = sum(end - start for start, end in resource_timelines[resource])
            capacity = self.resource_capacities[resource]
            utilization = (usage / capacity) / makespan * 100 if makespan > 0 else 0
            print(f"  {resource}: {usage}/{capacity} ({utilization:.1f}%)")

        return fig


def main():
    scheduler = JobSchedulerGA()
    try:
        scheduler.get_user_input()
        print("\nRunning Genetic Algorithm...")
        best_schedule = scheduler.run_ga(generations=100, pop_size=50)
        print("\n=== Final Results ===")
        scheduler.visualize_schedule(best_schedule)
    except ValueError as e:
        print(f"\nError: {e}")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")


if __name__ == "__main__":
    main()