#!/usr/bin/env python3
"""
University Time Table Scheduler using CSP, Backtracking with Heuristics, and Genetic Algorithm
"""

import csv
import argparse
import time
import random
import os
from collections import defaultdict, Counter
from typing import Dict, List, Set, Tuple, Any, Optional
import numpy as np
import sys


class TimeTableScheduler:
    """
    University Time Table Scheduler using CSP, Backtracking with Heuristics, and Genetic Algorithm
    """

    def __init__(self, courses_file: str, teachers_file: str, rooms_file: str):
        """
        Initialize the TimeTableScheduler with data files
        """
        self.courses = {}
        self.teachers = {}
        self.rooms = {}
        self.course_to_teachers = defaultdict(list)

        self.lecture_slots = {
            1: "8:30 - 9:50",
            2: "10:00 - 11:20",
            3: "11:30 - 12:50",
            4: "1:00 - 2:20",
            5: "2:30 - 3:50",
            6: "4:00 - 5:20"
        }
        
        self.lab_slots = {
            1: "8:30 - 11:20",
            2: "11:30 - 2:20",
            3: "2:30 - 5:20"
        }
        
        self.days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
        
        self.load_courses(courses_file)
        self.load_teachers(teachers_file)
        self.load_rooms(rooms_file)
        
        self.variables = []
        self.domains = {}
        self.schedule = {}
        self.backtrack_count = 0
        self.assignments_tried = 0
        self.fitness_cache = {}

    def load_courses(self, file_path: str) -> None:
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    course_id = row['course_id']
                    self.courses[course_id] = {
                        'name': row['course_name'],
                        'dept': row['course_dept'],
                        'credit_hours': int(row['course_credit_hours'])
                    }
        except FileNotFoundError:
            print(f"Error: Course file '{file_path}' not found.")
            raise SystemExit(1)
        except Exception as e:
            print(f"Error loading courses: {str(e)}")
            raise SystemExit(1)

    def load_teachers(self, file_path: str) -> None:
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    teacher_id = row['teacher_id']
                    course_name = row['teacher_course']
                    if teacher_id not in self.teachers:
                        self.teachers[teacher_id] = {
                            'name': row['teacher_name'],
                            'dept': row['teacher_dept'],
                            'courses': [course_name]
                        }
                    else:
                        self.teachers[teacher_id]['courses'].append(course_name)
                    self.course_to_teachers[course_name].append(teacher_id)
            # Validate that every course has at least one teacher
            unassigned_courses = []
            for course_id, course_info in self.courses.items():
                if not self.course_to_teachers.get(course_info['name'], []):
                    unassigned_courses.append(f"{course_id}: {course_info['name']}")
            if unassigned_courses:
                print(f"Error: The following courses have no teachers assigned in {file_path}:")
                for course in unassigned_courses:
                    print(f"  - {course}")
                print("Please update Teachers.csv to assign teachers to these courses.")
                raise SystemExit(1)
        except FileNotFoundError:
            print(f"Error: Teachers file '{file_path}' not found.")
            raise SystemExit(1)
        except Exception as e:
            print(f"Error loading teachers: {str(e)}")
            raise SystemExit(1)

    def load_rooms(self, file_path: str) -> None:
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    room_number = row['room_number']
                    self.rooms[room_number] = {
                        'type': row['room_type']
                    }
        except FileNotFoundError:
            print(f"Error: Rooms file '{file_path}' not found.")
            raise SystemExit(1)
        except Exception as e:
            print(f"Error loading rooms: {str(e)}")
            raise SystemExit(1)

    def setup_csp(self) -> None:
        self.variables = []
        for course_id, course_info in self.courses.items():
            if course_info['credit_hours'] == 3:
                self.variables.append((course_id, 1))
                self.variables.append((course_id, 2))
            else:
                self.variables.append((course_id, 1))
        
        for var in self.variables:
            course_id, slot_number = var
            course_info = self.courses[course_id]
            is_lab = course_info['credit_hours'] == 1
            self.domains[var] = []
            for day in self.days:
                time_slots = self.lab_slots if is_lab else self.lecture_slots
                for time_slot in time_slots:
                    suitable_rooms = [room for room, info in self.rooms.items() 
                                     if (is_lab and info['type'] == 'lab') or 
                                        (not is_lab and info['type'] == 'lecture')]
                    for room in suitable_rooms:
                        self.domains[var].append((day, int(time_slot), room))

    def get_conflicts(self, var: tuple, value: tuple, assignment: Dict) -> int:
        course_id, slot_number = var
        day, time_slot, room = value
        course_info = self.courses[course_id]
        course_name = course_info['name']
        dept = course_info['dept']
        teachers_for_course = self.course_to_teachers.get(course_name, [])
        conflicts = 0
        
        for assigned_var, assigned_value in assignment.items():
            assigned_course_id, assigned_slot = assigned_var
            assigned_day, assigned_time, assigned_room = assigned_value
            assigned_course_info = self.courses[assigned_course_id]
            assigned_course_name = assigned_course_info['name']
            assigned_dept = assigned_course_info['dept']
            if var == assigned_var:
                continue
            teachers_for_assigned = self.course_to_teachers.get(assigned_course_name, [])
            if day == assigned_day and time_slot == assigned_time and room == assigned_room:
                conflicts += 1
            if any(teacher in teachers_for_assigned for teacher in teachers_for_course) and \
               day == assigned_day and time_slot == assigned_time:
                conflicts += 1
            if dept == assigned_dept and day == assigned_day and time_slot == assigned_time:
                conflicts += 1
            if course_id == assigned_course_id and \
               ((day == "Monday" and assigned_day == "Tuesday") or 
                (day == "Tuesday" and assigned_day == "Monday")) and \
               time_slot == assigned_time:
                conflicts += 1
            if course_id == assigned_course_id and day == assigned_day:
                conflicts += 1
        return conflicts

    def forward_checking(self, var: tuple, value: tuple, assignment: Dict) -> Dict:
        course_id, slot_number = var
        day, time_slot, room = value
        course_info = self.courses[course_id]
        course_name = course_info['name']
        dept = course_info['dept']
        teachers_for_course = self.course_to_teachers.get(course_name, [])
        new_domains = {v: list(self.domains[v]) for v in self.variables if v not in assignment}
        
        for unassigned_var in new_domains:
            unassigned_course_id, unassigned_slot = unassigned_var
            unassigned_course_info = self.courses[unassigned_course_id]
            unassigned_course_name = unassigned_course_info['name']
            unassigned_dept = unassigned_course_info['dept']
            teachers_for_unassigned = self.course_to_teachers.get(unassigned_course_name, [])
            new_domains[unassigned_var] = [
                (d, t, r) for d, t, r in new_domains[unassigned_var]
                if not (
                    (d == day and t == time_slot and r == room) or
                    (any(teacher in teachers_for_course for teacher in teachers_for_unassigned) and 
                     d == day and t == time_slot) or
                    (dept == unassigned_dept and d == day and t == time_slot) or
                    (unassigned_course_id == course_id and
                     ((d == "Monday" and day == "Tuesday") or 
                      (d == "Tuesday" and day == "Monday")) and
                     t == time_slot) or
                    (unassigned_course_id == course_id and d == day)
                )
            ]
            if not new_domains[unassigned_var]:
                return None
        return new_domains

    def select_unassigned_variable(self, assignment: Dict, domains: Dict) -> Optional[tuple]:
        unassigned = [var for var in self.variables if var not in assignment]
        if not unassigned:
            return None
        mrv_candidates = sorted(unassigned, key=lambda var: len(domains[var]))
        min_domain_size = len(domains[mrv_candidates[0]])
        min_vars = [var for var in mrv_candidates if len(domains[var]) == min_domain_size]
        if len(min_vars) == 1:
            return min_vars[0]
        return max(min_vars, key=lambda var: sum(1 for other_var in unassigned 
                                               if other_var != var and 
                                               self.has_constraint(var, other_var)))
    
    def has_constraint(self, var1: tuple, var2: tuple) -> bool:
        course_id1, _ = var1
        course_id2, _ = var2
        course_info1 = self.courses[course_id1]
        course_info2 = self.courses[course_id2]
        if course_info1['dept'] == course_info2['dept']:
            return True
        teachers1 = self.course_to_teachers.get(course_info1['name'], [])
        teachers2 = self.course_to_teachers.get(course_info2['name'], [])
        if any(teacher in teachers2 for teacher in teachers1):
            return True
        if course_id1 == course_id2:
            return True
        return False

    def order_domain_values(self, var: tuple, assignment: Dict, domains: Dict) -> List:
        conflicts = {}
        for value in domains[var]:
            conflicts[value] = self.get_conflicts(var, value, assignment)
        return sorted(domains[var], key=lambda value: conflicts[value])

    def backtrack(self, assignment: Dict, domains: Dict) -> Optional[Dict]:
        if len(assignment) == len(self.variables):
            return assignment
        var = self.select_unassigned_variable(assignment, domains)
        ordered_values = self.order_domain_values(var, assignment, domains)
        for value in ordered_values:
            self.assignments_tried += 1
            if self.get_conflicts(var, value, assignment) == 0:
                assignment[var] = value
                new_domains = self.forward_checking(var, value, assignment)
                if new_domains is not None:
                    result = self.backtrack(assignment, new_domains)
                    if result is not None:
                        return result
                del assignment[var]
                self.backtrack_count += 1
        return None

    def solve_csp(self) -> bool:
        print("Setting up CSP...")
        self.setup_csp()
        print(f"Total variables: {len(self.variables)}")
        print("Starting backtracking search with heuristics...")
        start_time = time.time()
        assignment = {}
        result = self.backtrack(assignment, self.domains)
        end_time = time.time()
        if result is not None:
            self.schedule = result
            print(f"CSP Solution found in {end_time - start_time:.2f} seconds!")
            print(f"Backtracking occurred {self.backtrack_count} times")
            print(f"Total assignments tried: {self.assignments_tried}")
            return True
        else:
            print("No CSP solution found!")
            print(f"Search time: {end_time - start_time:.2f} seconds")
            print(f"Backtracking occurred {self.backtrack_count} times")
            print(f"Total assignments tried: {self.assignments_tried}")
            return False

    def generate_individual(self) -> List[Tuple]:
        return [random.choice(self.domains[var]) for var in self.variables]

    def perturb_csp_solution(self, csp_solution: List[Tuple]) -> List[Tuple]:
        """Generate a perturbed version of the CSP solution"""
        perturbed = csp_solution[:]
        num_perturbations = max(1, len(perturbed) // 10)  # Perturb ~10% of genes
        for _ in range(num_perturbations):
            idx = random.randint(0, len(perturbed) - 1)
            var = self.variables[idx]
            perturbed[idx] = random.choice(self.domains[var])
        return perturbed

    def evaluate_individual(self, individual: List[Tuple]) -> Tuple[float, Dict]:
        """
        Evaluate an individual's fitness (lower is better).
        Returns (fitness, breakdown) where breakdown contains contributions from each constraint.
        """
        individual_tuple = tuple(individual)
        if individual_tuple in self.fitness_cache:
            return self.fitness_cache[individual_tuple]
        
        assignment = {var: value for var, value in zip(self.variables, individual)}
        fitness = 0.0
        breakdown = {
            'hard_conflicts': 0,
            'day_imbalance': 0,
            'undesirable_slots': 0,
            'teacher_gaps': 0
        }
        
        # Hard constraints (weight: 100 per conflict)
        for var, value in assignment.items():
            conflicts = self.get_conflicts(var, value, assignment)
            breakdown['hard_conflicts'] += conflicts
            fitness += conflicts * 100
        
        # Soft constraint: Day imbalance (weight: 10)
        day_counts = Counter(day for _, (day, _, _) in assignment.items())
        max_day_load = max(day_counts.values()) if day_counts else 0
        min_day_load = min(day_counts.values()) if day_counts else 0
        breakdown['day_imbalance'] = max_day_load - min_day_load
        fitness += breakdown['day_imbalance'] * 10
        
        # Soft constraint: Undesirable time slots (weight: 5)
        for var, (_, time_slot, _) in assignment.items():
            course_id, _ = var
            is_lab = self.courses[course_id]['credit_hours'] == 1
            if (not is_lab and time_slot in [1, 6]) or (is_lab and time_slot == 3):
                breakdown['undesirable_slots'] += 1
                fitness += 5
        
        # Soft constraint: Teacher schedule gaps (weight: 2 per gap)
        teacher_schedules = defaultdict(list)
        for var, (day, time_slot, _) in assignment.items():
            course_id, _ = var
            course_name = self.courses[course_id]['name']
            for teacher_id in self.course_to_teachers.get(course_name, []):
                teacher_schedules[teacher_id].append((day, time_slot))
        
        for teacher_id, schedule in teacher_schedules.items():
            for day in self.days:
                day_slots = sorted([t for d, t in schedule if d == day])
                if len(day_slots) > 1:
                    gaps = sum(day_slots[i] - day_slots[i-1] - 1 for i in range(1, len(day_slots)))
                    breakdown['teacher_gaps'] += gaps
                    fitness += gaps * 2
        
        self.fitness_cache[individual_tuple] = (fitness, breakdown)
        return fitness, breakdown

    def crossover(self, ind1: List[Tuple], ind2: List[Tuple]) -> Tuple[List[Tuple], List[Tuple]]:
        cx_point = len(ind1) // 2
        ind1[cx_point:], ind2[cx_point:] = ind2[cx_point:], ind1[cx_point:]
        return ind1, ind2

    def mutate(self, individual: List[Tuple], indpb: float = 0.05) -> List[Tuple]:
        for i, var in enumerate(self.variables):
            if random.random() < indpb:
                individual[i] = random.choice(self.domains[var])
        return individual

    def tournament_selection(self, population: List[List[Tuple]], tournsize: int = 3) -> List[Tuple]:
        tournament = random.sample(population, tournsize)
        return min(tournament, key=lambda ind: self.evaluate_individual(ind)[0])

    def validate_solution(self, individual: List[Tuple]) -> bool:
        """Check if the solution has no hard constraint violations"""
        assignment = {var: value for var, value in zip(self.variables, individual)}
        for var, value in assignment.items():
            if self.get_conflicts(var, value, assignment) > 0:
                return False
        return True

    def solve_ga(self, population_size: int = 300, generations: int = 200, 
                 cxpb: float = 0.7, mutpb: float = 0.3, tournsize: int = 3) -> bool:
        print("Setting up Genetic Algorithm...")
        self.setup_csp()
        self.fitness_cache.clear()  # Clear cache for new run
        print(f"Total variables: {len(self.variables)}")
        print(f"GA Parameters: population_size={population_size}, generations={generations}, "
              f"crossover_prob={cxpb}, mutation_prob={mutpb}, tournament_size={tournsize}")
        print("Starting Genetic Algorithm...")
        print("Note: Fitness is a penalty score (lower is better). Decreasing fitness indicates better schedules.")
        start_time = time.time()
        
        # Initialize population
        population = [self.generate_individual() for _ in range(population_size)]
        
        # Seed with CSP solution (if available)
        if self.schedule:
            csp_solution = [self.schedule[var] for var in self.variables]
            population[0] = csp_solution
            for i in range(1, population_size // 10):
                population[i] = self.perturb_csp_solution(csp_solution)
        
        # Evolution loop
        for gen in range(generations):
            # Elitism: Preserve the best individual
            best_individual = min(population, key=lambda ind: self.evaluate_individual(ind)[0])
            offspring = [best_individual]
            
            # Generate offspring
            for _ in range((population_size - 1) // 2):
                parent1 = self.tournament_selection(population, tournsize)
                parent2 = self.tournament_selection(population, tournsize)
                if random.random() < cxpb:
                    child1, child2 = self.crossover(parent1[:], parent2[:])
                else:
                    child1, child2 = parent1[:], parent2[:]
                if random.random() < mutpb:
                    child1 = self.mutate(child1)
                if random.random() < mutpb:
                    child2 = self.mutate(child2)
                offspring.extend([child1, child2])
            
            # Ensure population size
            population = offspring[:population_size]
            
            # Print progress
            best_fitness, _ = self.evaluate_individual(best_individual)
            print(f"Generation {gen + 1}: Best Fitness = {best_fitness}")
        
        # Select best individual
        best_individual = min(population, key=lambda ind: self.evaluate_individual(ind)[0])
        self.schedule = {var: value for var, value in zip(self.variables, best_individual)}
        best_fitness, breakdown = self.evaluate_individual(best_individual)
        
        # Validate solution
        is_valid = self.validate_solution(best_individual)
        
        end_time = time.time()
        print(f"GA Solution found in {end_time - start_time:.2f} seconds!")
        print(f"Best fitness: {best_fitness} (lower is better, 0 is perfect)")
        print("Fitness breakdown:")
        print(f"  Hard constraint violations: {breakdown['hard_conflicts']} (x100 = {breakdown['hard_conflicts'] * 100})")
        print(f"  Day imbalance: {breakdown['day_imbalance']} classes (x10 = {breakdown['day_imbalance'] * 10})")
        print(f"  Undesirable time slots: {breakdown['undesirable_slots']} slots (x5 = {breakdown['undesirable_slots'] * 5})")
        print(f"  Teacher schedule gaps: {breakdown['teacher_gaps']} gaps (x2 = {breakdown['teacher_gaps'] * 2})")
        print(f"Solution valid (no hard constraint violations): {is_valid}")
        if not is_valid:
            print("Warning: The GA solution contains hard constraint violations.")
        return is_valid

    def print_schedule(self, method: str = "Unknown") -> None:
        if not self.schedule:
            print(f"No {method} schedule to print!")
            return
        print(f"\n===== {method.upper()} SCHEDULE =====")
        day_time_schedule = defaultdict(lambda: defaultdict(list))
        for (course_id, slot_number), (day, time_slot, room) in self.schedule.items():
            course_info = self.courses[course_id]
            course_name = course_info['name']
            dept = course_info['dept']
            credit_hours = course_info['credit_hours']
            teachers_for_course = self.course_to_teachers.get(course_name, [])
            teacher_names = [self.teachers[t]['name'] for t in teachers_for_course]
            day_time_schedule[day][time_slot].append({
                'course_id': course_id,
                'course_name': course_name,
                'dept': dept,
                'credit_hours': credit_hours,
                'room': room,
                'teachers': teacher_names
            })
        for day in self.days:
            print(f"\n=== {day} ===")
            used_slots = set(slot for slot in day_time_schedule[day])
            for slot in sorted(used_slots):
                time_str = (self.lab_slots[slot] if any(c['credit_hours'] == 1 for c in day_time_schedule[day][slot])
                           else self.lecture_slots[slot])
                print(f"\nTime: {time_str}")
                for course in day_time_schedule[day][slot]:
                    course_type = "Lab" if course['credit_hours'] == 1 else "Lecture"
                    teachers_str = ", ".join(course['teachers']) if course['teachers'] else "None"
                    print(f"  {course['course_id']} - {course['course_name']} ({course['dept']}) - {course_type}")
                    print(f"  Room: {course['room']}")
                    print(f"  Teacher(s): {teachers_str}")
                    print()

    def export_schedule_to_csv(self, output_file: str, method: str = "Unknown") -> None:
        if not self.schedule:
            print(f"No {method} schedule to export!")
            return
        try:
            with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
                fieldnames = ['Method', 'Day', 'Time Slot', 'Time', 'Course ID', 'Course Name', 
                            'Department', 'Credit Hours', 'Room', 'Teachers']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                for (course_id, slot_number), (day, time_slot, room) in self.schedule.items():
                    course_info = self.courses[course_id]
                    course_name = course_info['name']
                    dept = course_info['dept']
                    credit_hours = course_info['credit_hours']
                    time_str = self.lab_slots[time_slot] if credit_hours == 1 else self.lecture_slots[time_slot]
                    teachers_for_course = self.course_to_teachers.get(course_name, [])
                    teacher_names = [self.teachers[t]['name'] for t in teachers_for_course]
                    writer.writerow({
                        'Method': method,
                        'Day': day,
                        'Time Slot': time_slot,
                        'Time': time_str,
                        'Course ID': course_id,
                        'Course Name': course_name,
                        'Department': dept,
                        'Credit Hours': credit_hours,
                        'Room': room,
                        'Teachers': ", ".join(teacher_names) if teacher_names else "None"
                    })
            print(f"{method} schedule exported to {output_file}")
        except Exception as e:
            print(f"Error exporting {method} schedule: {str(e)}")

    def analyze_schedule(self) -> Dict:
        if not self.schedule:
            return {"error": "No schedule to analyze"}
        stats = {
            "total_courses": len(self.courses),
            "total_slots_scheduled": len(self.schedule),
            "rooms_usage": Counter(),
            "day_distribution": Counter(),
            "time_slot_distribution": Counter(),
            "dept_distribution": Counter()
        }
        for (course_id, slot_number), (day, time_slot, room) in self.schedule.items():
            stats["rooms_usage"][room] += 1
            stats["day_distribution"][day] += 1
            stats["time_slot_distribution"][time_slot] += 1
            dept = self.courses[course_id]['dept']
            stats["dept_distribution"][dept] += 1
        return stats

    def print_analysis(self, stats: Dict, method: str = "Unknown") -> None:
        print(f"\n===== {method.upper()} SCHEDULE ANALYSIS =====")
        print(f"Total courses: {stats['total_courses']}")
        print(f"Total scheduled slots: {stats['total_slots_scheduled']}")
        print("\nDay Distribution:")
        for day in self.days:
            count = stats['day_distribution'].get(day, 0)
            print(f"  {day}: {count} classes")
        print("\nRoom Usage:")
        for room, count in stats['rooms_usage'].most_common():
            print(f"  {room}: {count} classes")
        print("\nTime Slot Distribution:")
        for slot in sorted(stats['time_slot_distribution'].keys()):
            count = stats['time_slot_distribution'][slot]
            print(f"  Slot {slot}: {count} classes")
        print("\nDepartment Distribution:")
        for dept, count in stats['dept_distribution'].items():
            print(f"  {dept}: {count} classes")

    def compare_solutions(self, csp_stats: Dict, ga_stats: Dict, ga_fitness: float, ga_valid: bool) -> None:
        print("\n===== CSP vs GA COMPARISON =====")
        print("\n1. Day Distribution Comparison:")
        print(f"{'Day':<12} {'CSP Classes':<12} {'GA Classes':<12}")
        print("-" * 36)
        for day in self.days:
            csp_count = csp_stats['day_distribution'].get(day, 0)
            ga_count = ga_stats['day_distribution'].get(day, 0)
            print(f"{day:<12} {csp_count:<12} {ga_count:<12}")
        
        print("\n2. Solution Quality:")
        csp_balance = (csp_stats['day_distribution'].get(max(csp_stats['day_distribution'], key=csp_stats['day_distribution'].get, default=0), 0) -
                       csp_stats['day_distribution'].get(min(csp_stats['day_distribution'], key=csp_stats['day_distribution'].get, default=0), 0))
        ga_balance = (ga_stats['day_distribution'].get(max(ga_stats['day_distribution'], key=ga_stats['day_distribution'].get, default=0), 0) -
                      ga_stats['day_distribution'].get(min(ga_stats['day_distribution'], key=ga_stats['day_distribution'].get, default=0), 0))
        print(f"CSP Day Balance (Max - Min): {csp_balance}")
        print(f"GA Day Balance (Max - Min): {ga_balance}")
        print(f"GA Fitness: {ga_fitness}")
        print(f"GA Valid (No Hard Constraints): {ga_valid}")
        
        print("\n3. Summary:")
        if ga_valid and csp_balance > ga_balance:
            print("GA produced a valid schedule with better day distribution.")
        elif ga_valid:
            print("GA produced a valid schedule, but day distribution is similar or worse than CSP.")
        else:
            print("GA produced a schedule with hard constraint violations; CSP is preferred.")


def main():
    parser = argparse.ArgumentParser(description='University Time Table Scheduler')
    parser.add_argument('--courses', default='Courses.csv', help='Path to courses CSV file')
    parser.add_argument('--teachers', default='Teachers.csv', help='Path to teachers CSV file')
    parser.add_argument('--rooms', default='Rooms.csv', help='Path to rooms CSV file')
    parser.add_argument('--output', default='schedule.csv', help='Path to output CSV file')
    parser.add_argument('--method', choices=['csp', 'ga', 'both'], default=None,
                       help='Scheduling method: csp, ga, or both')
    parser.add_argument('-f', help='Jupyter kernel file (ignored)', action='store', required=False)
    
    args = parser.parse_args()
    
    for file_path in [args.courses, args.teachers, args.rooms]:
        if not os.path.exists(file_path):
            print(f"Error: File '{file_path}' does not exist.")
            return
    
    print("=== University Time Table Scheduler ===")
    print(f"Loading data from: {args.courses}, {args.teachers}, {args.rooms}")
    
    # Prompt for method if not specified or invalid
    method = args.method
    if method not in ['csp', 'ga', 'both']:
        print("\nNo valid scheduling method specified.")
        while method not in ['csp', 'ga', 'both']:
            method = input("Choose scheduling method (csp, ga, or both): ").lower()
            if method not in ['csp', 'ga', 'both']:
                print("Invalid choice. Please enter 'csp', 'ga', or 'both'.")
    
    print(f"Scheduling method: {method.upper()}")
    
    scheduler = TimeTableScheduler(args.courses, args.teachers, args.rooms)
    
    csp_schedule = None
    csp_stats = None
    ga_schedule = None
    ga_stats = None
    ga_fitness = None
    ga_valid = False
    
    if method in ['csp', 'both']:
        if scheduler.solve_csp():
            csp_schedule = scheduler.schedule.copy()
            scheduler.print_schedule(method="CSP")
            scheduler.export_schedule_to_csv(args.output, method="CSP")
            csp_stats = scheduler.analyze_schedule()
            scheduler.print_analysis(csp_stats, method="CSP")
        else:
            print("Failed to generate a valid CSP schedule.")
    
    if method in ['ga', 'both']:
        # Restore CSP schedule if available for GA seeding
        if csp_schedule:
            scheduler.schedule = csp_schedule.copy()
        if scheduler.solve_ga():
            ga_schedule = scheduler.schedule.copy()
            ga_fitness = scheduler.evaluate_individual([scheduler.schedule[var] for var in scheduler.variables])[0]
            ga_valid = scheduler.validate_solution([scheduler.schedule[var] for var in scheduler.variables])
            scheduler.print_schedule(method="GA")
            scheduler.export_schedule_to_csv(args.output.replace('.csv', '_ga.csv'), method="GA")
            ga_stats = scheduler.analyze_schedule()
            scheduler.print_analysis(ga_stats, method="GA")
        else:
            print("Warning: GA schedule may contain conflicts. Consider increasing generations or population size.")
    
    # Compare solutions if both were run
    if method == 'both' and csp_stats and ga_stats:
        scheduler.compare_solutions(csp_stats, ga_stats, ga_fitness, ga_valid)


if __name__ == "__main__":
    main()