import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from backtracking import Job, Resource, JobSchedulingProblem, BacktrackingAlgorithm
from genetic2 import JobSchedulerGA
from collections import defaultdict
import sys

class JobSchedulingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Job Scheduling Algorithms")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 700)
        self.root.configure(bg="#f5f5f5")
        
        # Style configuration
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure('.', background="#f5f5f5")
        self.style.configure('TFrame', background="#f5f5f5")
        self.style.configure('TLabel', background="#f5f5f5", font=('Segoe UI', 10))
        self.style.configure('TButton', font=('Segoe UI', 10), padding=6)
        self.style.configure('Header.TLabel', font=('Segoe UI', 14, 'bold'))
        self.style.configure('Title.TLabel', font=('Segoe UI', 18, 'bold'), foreground="#2c3e50")
        self.style.configure('TNotebook', background="#f5f5f5")
        self.style.configure('TNotebook.Tab', font=('Segoe UI', 10, 'bold'), padding=[10, 5])
        self.style.map('TNotebook.Tab', background=[('selected', '#3498db'), ('active', '#2980b9')])
        
        # Colors
        self.primary_color = "#3498db"
        self.secondary_color = "#2980b9"
        self.accent_color = "#e74c3c"
        self.success_color = "#2ecc71"
        self.light_color = "#ecf0f1"
        self.dark_color = "#2c3e50"
        
        # Initialize frames
        self.create_algorithm_selection_frame()
        self.create_backtracking_frame()
        self.create_genetic_frame()
        
        # Show initial frame
        self.show_algorithm_selection()
        self.center_window()

    def center_window(self):
        """Center the window on the screen"""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')

    def create_algorithm_selection_frame(self):
        """Create the frame for algorithm selection"""
        self.algorithm_selection_frame = ttk.Frame(self.root)
        
        # Title
        title_label = ttk.Label(
            self.algorithm_selection_frame, 
            text="Job Scheduling Algorithms", 
            style="Title.TLabel"
        )
        title_label.pack(pady=40)
        
        # Description
        desc_label = ttk.Label(
            self.algorithm_selection_frame,
            text="Select an algorithm to solve the job scheduling problem:",
            style="Header.TLabel"
        )
        desc_label.pack(pady=20)
        
        # Algorithm selection buttons
        btn_frame = ttk.Frame(self.algorithm_selection_frame)
        btn_frame.pack(pady=30)
        
        # Backtracking button
        backtracking_btn = tk.Button(
            btn_frame,
            text="Backtracking Algorithm",
            command=self.show_backtracking,
            bg=self.primary_color,
            fg="white",
            font=('Segoe UI', 12, 'bold'),
            padx=30,
            pady=15,
            bd=0,
            relief=tk.FLAT,
            activebackground=self.secondary_color
        )
        backtracking_btn.pack(pady=15, fill=tk.X)
        
        # Genetic Algorithm button
        genetic_btn = tk.Button(
            btn_frame,
            text="Genetic Algorithm",
            command=self.show_genetic,
            bg=self.primary_color,
            fg="white",
            font=('Segoe UI', 12, 'bold'),
            padx=30,
            pady=15,
            bd=0,
            relief=tk.FLAT,
            activebackground=self.secondary_color
        )
        genetic_btn.pack(pady=15, fill=tk.X)
        
        # Exit button
        exit_btn = tk.Button(
            btn_frame,
            text="Exit",
            command=self.root.quit,
            bg=self.accent_color,
            fg="white",
            font=('Segoe UI', 12, 'bold'),
            padx=30,
            pady=15,
            bd=0,
            relief=tk.FLAT,
            activebackground="#c0392b"
        )
        exit_btn.pack(pady=15, fill=tk.X)

    def create_backtracking_frame(self):
        """Create the frame for backtracking algorithm input and output"""
        self.backtracking_frame = ttk.Frame(self.root)
        
        # Header with back button
        header_frame = ttk.Frame(self.backtracking_frame)
        header_frame.pack(fill=tk.X, pady=10)
        
        back_btn = tk.Button(
            header_frame,
            text="← Back to Algorithm Selection",
            command=self.show_algorithm_selection,
            bg=self.dark_color,
            fg="white",
            font=('Segoe UI', 10, 'bold'),
            padx=15,
            pady=8,
            bd=0,
            relief=tk.FLAT,
            activebackground="#34495e"
        )
        back_btn.pack(side=tk.LEFT, padx=10)
        
        title_label = ttk.Label(
            header_frame,
            text="Backtracking Algorithm",
            style="Title.TLabel"
        )
        title_label.pack(side=tk.LEFT, expand=True)
        
        # Main content frame
        content_frame = ttk.Frame(self.backtracking_frame)
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Input frame
        input_frame = ttk.LabelFrame(
            content_frame,
            text="Input Parameters",
            padding=(15, 10)
        )
        input_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Jobs and resources input
        control_frame = ttk.Frame(input_frame)
        control_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(control_frame, text="Number of Jobs:").pack(side=tk.LEFT, padx=(0, 5))
        self.num_jobs_entry = ttk.Entry(control_frame, width=5)
        self.num_jobs_entry.pack(side=tk.LEFT, padx=(0, 15))
        
        ttk.Label(control_frame, text="Number of Resources:").pack(side=tk.LEFT, padx=(0, 5))
        self.num_resources_entry = ttk.Entry(control_frame, width=5)
        self.num_resources_entry.pack(side=tk.LEFT, padx=(0, 15))
        
        generate_btn = tk.Button(
            control_frame,
            text="Generate Input Fields",
            command=self.generate_backtracking_input_fields,
            bg=self.primary_color,
            fg="white",
            font=('Segoe UI', 10),
            padx=15,
            pady=5,
            bd=0,
            relief=tk.FLAT
        )
        generate_btn.pack(side=tk.LEFT, padx=5)
        
        # Job details frame (will be populated dynamically)
        self.job_details_frame = ttk.Frame(input_frame)
        self.job_details_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Resource details frame (will be populated dynamically)
        self.resource_details_frame = ttk.Frame(input_frame)
        self.resource_details_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Solve button
        solve_btn = tk.Button(
            input_frame,
            text="Solve with Backtracking",
            command=self.run_backtracking,
            bg=self.success_color,
            fg="white",
            font=('Segoe UI', 10, 'bold'),
            padx=15,
            pady=8,
            bd=0,
            relief=tk.FLAT,
            activebackground="#27ae60"
        )
        solve_btn.pack(pady=10)
        
        # Output frame with resizable panes
        output_frame = ttk.LabelFrame(
            content_frame,
            text="Results",
            padding=(15, 10)
        )
        output_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Create PanedWindow for resizable split
        pane = ttk.PanedWindow(output_frame, orient=tk.VERTICAL)
        pane.pack(fill=tk.BOTH, expand=True)
        
        # Gantt chart frame (75% of space)
        gantt_frame = ttk.Frame(pane)
        pane.add(gantt_frame, weight=3)
        
        self.backtracking_canvas_frame = ttk.Frame(gantt_frame)
        self.backtracking_canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        # Text output frame (25% of space)
        text_frame = ttk.Frame(pane)
        pane.add(text_frame, weight=1)
        
        self.backtracking_text_output = scrolledtext.ScrolledText(
            text_frame,
            wrap=tk.WORD,
            font=('Consolas', 10),
            padx=10,
            pady=10
        )
        self.backtracking_text_output.pack(fill=tk.BOTH, expand=True)
        self.backtracking_text_output.config(state=tk.DISABLED)

    def create_genetic_frame(self):
        """Create the frame for genetic algorithm input and output"""
        self.genetic_frame = ttk.Frame(self.root)
        
        # Header with back button
        header_frame = ttk.Frame(self.genetic_frame)
        header_frame.pack(fill=tk.X, pady=10)
        
        back_btn = tk.Button(
            header_frame,
            text="← Back to Algorithm Selection",
            command=self.show_algorithm_selection,
            bg=self.dark_color,
            fg="white",
            font=('Segoe UI', 10, 'bold'),
            padx=15,
            pady=8,
            bd=0,
            relief=tk.FLAT,
            activebackground="#34495e"
        )
        back_btn.pack(side=tk.LEFT, padx=10)
        
        title_label = ttk.Label(
            header_frame,
            text="Genetic Algorithm",
            style="Title.TLabel"
        )
        title_label.pack(side=tk.LEFT, expand=True)
        
        # Main content frame
        content_frame = ttk.Frame(self.genetic_frame)
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Input frame
        input_frame = ttk.LabelFrame(
            content_frame,
            text="Input Parameters",
            padding=(15, 10)
        )
        input_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Jobs and resources input
        control_frame = ttk.Frame(input_frame)
        control_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(control_frame, text="Number of Jobs:").pack(side=tk.LEFT, padx=(0, 5))
        self.ga_num_jobs_entry = ttk.Entry(control_frame, width=5)
        self.ga_num_jobs_entry.pack(side=tk.LEFT, padx=(0, 15))
        
        ttk.Label(control_frame, text="Number of Resources:").pack(side=tk.LEFT, padx=(0, 5))
        self.ga_num_resources_entry = ttk.Entry(control_frame, width=5)
        self.ga_num_resources_entry.pack(side=tk.LEFT, padx=(0, 15))
        
        generate_btn = tk.Button(
            control_frame,
            text="Generate Input Fields",
            command=self.generate_genetic_input_fields,
            bg=self.primary_color,
            fg="white",
            font=('Segoe UI', 10),
            padx=15,
            pady=5,
            bd=0,
            relief=tk.FLAT
        )
        generate_btn.pack(side=tk.LEFT, padx=5)
        
        # Job details frame (will be populated dynamically)
        self.ga_job_details_frame = ttk.Frame(input_frame)
        self.ga_job_details_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Resource details frame (will be populated dynamically)
        self.ga_resource_details_frame = ttk.Frame(input_frame)
        self.ga_resource_details_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Solve button
        solve_btn = tk.Button(
            input_frame,
            text="Solve with Genetic Algorithm",
            command=self.run_genetic,
            bg=self.success_color,
            fg="white",
            font=('Segoe UI', 10, 'bold'),
            padx=15,
            pady=8,
            bd=0,
            relief=tk.FLAT,
            activebackground="#27ae60"
        )
        solve_btn.pack(pady=10)
        
        # Output frame with resizable panes
        output_frame = ttk.LabelFrame(
            content_frame,
            text="Results",
            padding=(15, 10)
        )
        output_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Create PanedWindow for resizable split
        pane = ttk.PanedWindow(output_frame, orient=tk.VERTICAL)
        pane.pack(fill=tk.BOTH, expand=True)
        
        # Gantt chart frame (75% of space)
        gantt_frame = ttk.Frame(pane)
        pane.add(gantt_frame, weight=3)
        
        self.genetic_canvas_frame = ttk.Frame(gantt_frame)
        self.genetic_canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        # Text output frame (25% of space)
        text_frame = ttk.Frame(pane)
        pane.add(text_frame, weight=1)
        
        self.genetic_text_output = scrolledtext.ScrolledText(
            text_frame,
            wrap=tk.WORD,
            font=('Consolas', 10),
            padx=10,
            pady=10
        )
        self.genetic_text_output.pack(fill=tk.BOTH, expand=True)
        self.genetic_text_output.config(state=tk.DISABLED)

    def show_algorithm_selection(self):
        """Show the algorithm selection frame"""
        self.hide_all_frames()
        self.algorithm_selection_frame.pack(fill=tk.BOTH, expand=True)

    def show_backtracking(self):
        """Show the backtracking algorithm frame"""
        self.hide_all_frames()
        self.backtracking_frame.pack(fill=tk.BOTH, expand=True)

    def show_genetic(self):
        """Show the genetic algorithm frame"""
        self.hide_all_frames()
        self.genetic_frame.pack(fill=tk.BOTH, expand=True)

    def hide_all_frames(self):
        """Hide all frames"""
        for frame in [self.algorithm_selection_frame, self.backtracking_frame, self.genetic_frame]:
            frame.pack_forget()

    def generate_backtracking_input_fields(self):
        """Generate input fields for job and resource details based on user input"""
        try:
            num_jobs = int(self.num_jobs_entry.get())
            num_resources = int(self.num_resources_entry.get())
            
            if num_jobs <= 0 or num_resources <= 0:
                raise ValueError("Number of jobs and resources must be positive integers")
                
            # Clear previous widgets
            for widget in self.job_details_frame.winfo_children():
                widget.destroy()
            for widget in self.resource_details_frame.winfo_children():
                widget.destroy()
                
            # Create job input fields
            ttk.Label(self.job_details_frame, text="Job Details", style="Header.TLabel").pack(anchor=tk.W)
            
            self.job_entries = []
            for i in range(1, num_jobs + 1):
                job_frame = ttk.Frame(self.job_details_frame)
                job_frame.pack(fill=tk.X, pady=3)
                
                ttk.Label(job_frame, text=f"Job {i}:").pack(side=tk.LEFT)
                
                ttk.Label(job_frame, text="Processing Time:").pack(side=tk.LEFT, padx=(10, 0))
                processing_time_entry = ttk.Entry(job_frame, width=5)
                processing_time_entry.pack(side=tk.LEFT)
                
                ttk.Label(job_frame, text="Dependency (0 if none):").pack(side=tk.LEFT, padx=(10, 0))
                dependency_entry = ttk.Entry(job_frame, width=5)
                dependency_entry.pack(side=tk.LEFT)
                
                self.job_entries.append((processing_time_entry, dependency_entry))
                
            # Create resource input fields
            ttk.Label(self.resource_details_frame, text="Resource Details", style="Header.TLabel").pack(anchor=tk.W)
            
            self.resource_entries = []
            for i in range(1, num_resources + 1):
                resource_frame = ttk.Frame(self.resource_details_frame)
                resource_frame.pack(fill=tk.X, pady=3)
                
                ttk.Label(resource_frame, text=f"Resource {i} Capacity:").pack(side=tk.LEFT)
                capacity_entry = ttk.Entry(resource_frame, width=5)
                capacity_entry.pack(side=tk.LEFT)
                
                self.resource_entries.append(capacity_entry)
                
        except ValueError as e:
            messagebox.showerror("Input Error", str(e))

    def generate_genetic_input_fields(self):
        """Generate input fields for job and resource details based on user input for GA"""
        try:
            num_jobs = int(self.ga_num_jobs_entry.get())
            num_resources = int(self.ga_num_resources_entry.get())
            
            if num_jobs <= 0 or num_resources <= 0:
                raise ValueError("Number of jobs and resources must be positive integers")
                
            # Clear previous widgets
            for widget in self.ga_job_details_frame.winfo_children():
                widget.destroy()
            for widget in self.ga_resource_details_frame.winfo_children():
                widget.destroy()
                
            # Create job input fields
            ttk.Label(self.ga_job_details_frame, text="Job Details", style="Header.TLabel").pack(anchor=tk.W)
            
            self.ga_job_entries = []
            for i in range(1, num_jobs + 1):
                job_frame = ttk.Frame(self.ga_job_details_frame)
                job_frame.pack(fill=tk.X, pady=3)
                
                ttk.Label(job_frame, text=f"Job {i}:").pack(side=tk.LEFT)
                
                ttk.Label(job_frame, text="Duration:").pack(side=tk.LEFT, padx=(10, 0))
                duration_entry = ttk.Entry(job_frame, width=5)
                duration_entry.pack(side=tk.LEFT)
                
                ttk.Label(job_frame, text="Dependencies (comma separated):").pack(side=tk.LEFT, padx=(10, 0))
                dependency_entry = ttk.Entry(job_frame, width=20)
                dependency_entry.pack(side=tk.LEFT)
                
                self.ga_job_entries.append((duration_entry, dependency_entry))
                
            # Create resource input fields
            ttk.Label(self.ga_resource_details_frame, text="Resource Details", style="Header.TLabel").pack(anchor=tk.W)
            
            self.ga_resource_entries = []
            for i in range(1, num_resources + 1):
                resource_frame = ttk.Frame(self.ga_resource_details_frame)
                resource_frame.pack(fill=tk.X, pady=3)
                
                ttk.Label(resource_frame, text=f"Resource R{i} Capacity:").pack(side=tk.LEFT)
                capacity_entry = ttk.Entry(resource_frame, width=5)
                capacity_entry.pack(side=tk.LEFT)
                
                self.ga_resource_entries.append(capacity_entry)
                
        except ValueError as e:
            messagebox.showerror("Input Error", str(e))

    def run_backtracking(self):
        """Run the backtracking algorithm with the provided inputs"""
        try:
            # Clear previous output
            for widget in self.backtracking_canvas_frame.winfo_children():
                widget.destroy()
            self.backtracking_text_output.config(state=tk.NORMAL)
            self.backtracking_text_output.delete(1.0, tk.END)
            
            # Get job data
            jobs = []
            for i, (processing_time_entry, dependency_entry) in enumerate(self.job_entries, 1):
                try:
                    processing_time = int(processing_time_entry.get())
                    dependency = int(dependency_entry.get())
                    dependency = dependency if dependency != 0 else None
                    jobs.append(Job(i, processing_time, dependency))
                except ValueError:
                    raise ValueError(f"Invalid input for Job {i}")
                
            # Get resource data
            resources = []
            for i, capacity_entry in enumerate(self.resource_entries, 1):
                try:
                    capacity = int(capacity_entry.get())
                    resources.append(Resource(i, capacity))
                except ValueError:
                    raise ValueError(f"Invalid capacity for Resource {i}")
                
            # Create and solve problem
            problem = JobSchedulingProblem(jobs, resources)
            solver = BacktrackingAlgorithm(problem)
            
            # Display loading message
            self.backtracking_text_output.insert(tk.END, "Running Backtracking Algorithm...\n")
            self.backtracking_text_output.update()
            
            best_schedule = solver.solve()
            
            # Display text output
            self.backtracking_text_output.insert(tk.END, "\n=== Best Schedule ===\n")
            current_time = {res.resource_id: 0 for res in resources}
            end_times = []
            
            for job, resource in best_schedule:
                start_time = current_time[resource.resource_id]
                end_time = start_time + job.processing_time
                duration = end_time - start_time
                self.backtracking_text_output.insert(
                    tk.END,
                    f"Job {job.job_id} → Resource {resource.resource_id} | "
                    f"Start: {start_time:3d} | End: {end_time:3d} | Duration: {duration:3d}\n"
                )
                current_time[resource.resource_id] = end_time
                end_times.append(end_time)
                
            makespan = max(end_times) if end_times else 0
            self.backtracking_text_output.insert(tk.END, f"\n● Makespan: {makespan} time units\n")
            
            # Calculate resource utilization
            resource_usage = {res.resource_id: 0 for res in resources}
            for job, resource in best_schedule:
                resource_usage[resource.resource_id] += job.processing_time
                
            self.backtracking_text_output.insert(tk.END, "\n● Resource Utilization:\n")
            for res in resources:
                usage = resource_usage[res.resource_id]
                capacity = res.capacity
                utilization = usage / capacity if capacity > 0 else 0
                self.backtracking_text_output.insert(
                    tk.END,
                    f"  Resource {res.resource_id}: {usage:3d}/{capacity:3d} ({utilization:.1%})\n"
                )
            
            self.backtracking_text_output.config(state=tk.DISABLED)
            
            # Display the matplotlib figure with navigation toolbar
            fig = solver.display_schedule()
            
            if fig:
                canvas = FigureCanvasTkAgg(fig, master=self.backtracking_canvas_frame)
                canvas.draw()
                
                toolbar = NavigationToolbar2Tk(canvas, self.backtracking_canvas_frame)
                toolbar.update()
                toolbar.pack(side=tk.BOTTOM, fill=tk.X)
                
                canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
            
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")
            self.backtracking_text_output.insert(tk.END, f"\nError: {str(e)}")
            self.backtracking_text_output.config(state=tk.DISABLED)

    def run_genetic(self):
        """Run the genetic algorithm with the provided inputs"""
        try:
            # Clear previous output
            for widget in self.genetic_canvas_frame.winfo_children():
                widget.destroy()
            self.genetic_text_output.config(state=tk.NORMAL)
            self.genetic_text_output.delete(1.0, tk.END)
            
            # Create scheduler instance
            scheduler = JobSchedulerGA()
            
            # Get job data
            scheduler.jobs = []
            scheduler.job_dependencies = {}
            for i, (duration_entry, dependency_entry) in enumerate(self.ga_job_entries, 1):
                try:
                    duration = int(duration_entry.get())
                    deps = dependency_entry.get().strip()
                    dependencies = [int(d) for d in deps.split(",")] if deps else []
                    scheduler.jobs.append((i, duration))
                    scheduler.job_dependencies[i] = dependencies
                except ValueError:
                    raise ValueError(f"Invalid input for Job {i}")
                
            # Get resource data
            scheduler.resources = [f"R{i}" for i in range(1, len(self.ga_resource_entries) + 1)]
            scheduler.resource_capacities = {}
            for i, capacity_entry in enumerate(self.ga_resource_entries, 1):
                try:
                    capacity = int(capacity_entry.get())
                    scheduler.resource_capacities[f"R{i}"] = capacity
                except ValueError:
                    raise ValueError(f"Invalid capacity for Resource R{i}")
                
            # Run the algorithm with default parameters
            self.genetic_text_output.insert(tk.END, "Running Genetic Algorithm...\n")
            self.genetic_text_output.update()
            
            best_schedule = scheduler.run_ga(generations=100, pop_size=50)
            
            # Get the figure from visualization
            fig = scheduler.visualize_schedule(best_schedule)
            
            # Display the matplotlib figure with navigation toolbar
            canvas = FigureCanvasTkAgg(fig, master=self.genetic_canvas_frame)
            canvas.draw()
            
            toolbar = NavigationToolbar2Tk(canvas, self.genetic_canvas_frame)
            toolbar.update()
            toolbar.pack(side=tk.BOTTOM, fill=tk.X)
            
            canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
            
            # Display text output
            self.genetic_text_output.insert(tk.END, "\n=== Schedule Statistics ===\n")
            
            # Calculate makespan and utilization
            resource_timelines = defaultdict(list)
            job_completion = {}
            segment_times = {}
            
            for job_id, seg_id, duration, resource in best_schedule[0]:
                dep_time = max(
                    [segment_times.get((dep, s), 0)
                     for dep in scheduler.job_dependencies.get(job_id, [])
                     for s in [seg[1] for seg in best_schedule[0] if seg[0] == dep]],
                    default=0
                )
                
                resource_available = resource_timelines[resource][-1][1] if resource_timelines[resource] else 0
                start = max(dep_time, resource_available)
                end = start + duration
                
                resource_timelines[resource].append((start, end))
                segment_times[(job_id, seg_id)] = end
                job_completion[job_id] = end
                
            makespan = max(job_completion.values()) if job_completion else 0
            self.genetic_text_output.insert(tk.END, f"● Makespan: {makespan} time units\n")
            
            self.genetic_text_output.insert(tk.END, "\n● Resource Utilization:\n")
            for resource in scheduler.resources:
                usage = sum(end - start for start, end in resource_timelines[resource])
                capacity = scheduler.resource_capacities[resource]
                utilization = (usage / capacity) / makespan * 100 if makespan > 0 else 0
                self.genetic_text_output.insert(
                    tk.END,
                    f"  {resource}: {usage:3d}/{capacity:3d} ({utilization:.1f}%)\n"
                )
            
            # Add performance metrics if available
            if hasattr(scheduler, 'performance'):
                self.genetic_text_output.insert(tk.END, "\n● Algorithm Performance:\n")
                self.genetic_text_output.insert(tk.END, f"  Final makespan: {scheduler.performance['makespan'][-1]:.2f}\n")
                self.genetic_text_output.insert(tk.END, f"  Population diversity: {scheduler.performance['diversity'][-1]}\n")
                
            self.genetic_text_output.config(state=tk.DISABLED)
            
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")
            self.genetic_text_output.insert(tk.END, f"\nError: {str(e)}")
            self.genetic_text_output.config(state=tk.DISABLED)

if __name__ == "__main__":
    root = tk.Tk()
    try:
        app = JobSchedulingApp(root)
        root.mainloop()
    except Exception as e:
        messagebox.showerror("Fatal Error", f"The application encountered an error and will close:\n{str(e)}")
        sys.exit(1)