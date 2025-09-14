# BACKTRACKING
import matplotlib.pyplot as plt

class Job:
    def __init__(self, job_id, processing_time, dependency=None):
            self.job_id = job_id
            self.processing_time = processing_time
            self.dependency = dependency

class Resource:
    def __init__(self, resource_id, capacity):
        self.resource_id = resource_id
        self.capacity = capacity

class JobSchedulingProblem:
    def __init__(self, jobs, resources):
        self.jobs = jobs
        self.resources = resources

class BacktrackingAlgorithm:
    def __init__(self, problem):
        self.problem = problem
        self.best_schedule = []
        self.min_makespan = float('inf')

    def is_valid_schedule(self, schedule):
        resource_usage = {res.resource_id: 0 for res in self.problem.resources}
        job_times = {}  # Track start and end times of each job: {job_id: (start, end)}

        for job, resource in schedule:
            # Check if dependency is satisfied
            if job.dependency:
                if job.dependency not in job_times:
                    return False  # Dependency not scheduled yet
                dep_end_time = job_times[job.dependency][1]
                if resource_usage[resource.resource_id] < dep_end_time:
                    return False  # Job starts before dependency finishes

            # Check resource capacity
            if resource_usage[resource.resource_id] + job.processing_time > resource.capacity:
                return False

            # Update resource usage and job times
            start_time = resource_usage[resource.resource_id]
            end_time = start_time + job.processing_time
            resource_usage[resource.resource_id] = end_time
            job_times[job.job_id] = (start_time, end_time)

        return True

    def calculate_makespan(self, schedule):
        current_time = {res.resource_id: 0 for res in self.problem.resources}
        for job, resource in schedule:
            current_time[resource.resource_id] += job.processing_time
        return max(current_time.values())

    def backtrack(self, schedule, remaining_jobs):
        if not remaining_jobs:
            makespan = self.calculate_makespan(schedule)
            if makespan < self.min_makespan:
                self.min_makespan = makespan
                self.best_schedule = schedule.copy()
            return

        for i, job in enumerate(remaining_jobs):
            for resource in self.problem.resources:
                schedule.append((job, resource))
                if self.is_valid_schedule(schedule):
                    self.backtrack(schedule, remaining_jobs[:i] + remaining_jobs[i+1:])
                schedule.pop()

    def solve(self):
        self.backtrack([], self.problem.jobs)
        self.display_schedule()
        return self.best_schedule

    def display_schedule(self):
        if not self.best_schedule:
            print("No valid schedule found.")
            return None  # Return None if no schedule
        
        # Create and return the figure without showing it
        fig, ax = plt.subplots()
        
        current_time = {res.resource_id: 0 for res in self.problem.resources}
        gantt_data = []  # To store data for Gantt chart

        for job, resource in self.best_schedule:
            start_time = current_time[resource.resource_id]
            end_time = start_time + job.processing_time
            duration = end_time - start_time
            gantt_data.append((resource.resource_id, job.job_id, start_time, duration))
            current_time[resource.resource_id] = end_time

        # Gantt Chart Drawing
        for resource_id, job_id, start, duration in gantt_data:
            ax.barh(y=f"Resource {resource_id}", width=duration, left=start, height=0.5, label=f"Job {job_id}")
            ax.text(start + duration/2, resource_id - 1, f"Job {job_id}", 
                    va='center', ha='center', color='white', fontsize=8)

        ax.set_xlabel("Time")
        ax.set_ylabel("Resources")
        ax.set_title("Gantt Chart of Schedule")
        plt.grid(True)
        plt.tight_layout()
        
        return fig  # Return the figure instead of showing it


# --------------------------
# MAIN FUNCTION
# --------------------------

def main():
    # Step 1: Take input for jobs
    jobs = []
    num_jobs = int(input("Enter the number of jobs: "))

    for i in range(1, num_jobs + 1):
        processing_time = int(input(f"Enter processing time for Job {i}: "))
        dep = int(input(f"Enter dependency for Job {i} (0 if none): "))
        dependency = dep if dep != 0 else None
        jobs.append(Job(i, processing_time, dependency))

    # Step 2: Take input for resources
    resources = []
    num_resources = int(input("\nEnter the number of resources: "))
    for i in range(1, num_resources + 1):
        resource_id = i  # Or ask user for ID
        capacity = int(input(f"Enter capacity for Resource {i}: "))
        resources.append(Resource(resource_id, capacity))

    # Step 3: Create the problem
    problem = JobSchedulingProblem(jobs, resources)

    # Step 4: Run the solver
    solver = BacktrackingAlgorithm(problem)
    solver.solve()

# Run the program
if __name__ == "__main__":
    main()