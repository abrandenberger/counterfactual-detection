import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.special import binom, comb
from joblib import Parallel, delayed
import matplotlib.patches as patches

def simulate_tree(h,D,d):
    ss_time = None
    infection_times = [0]
    last_layer = [0]
    for i in range(h):
        new_last_layer = []
        for t in last_layer:
            for k in range(d):
                new_last_layer += [t + np.random.exponential()]
        infection_times += last_layer
        ss_time = last_layer[0] # time of the super-spreader
        last_layer = new_last_layer
    infection_times += last_layer
    # adding neighbors of the super-spreader
    if ss_time is not None:
        infection_times += [ss_time + np.random.exponential() for j in range(D)]
    return sorted(infection_times), ss_time

def simulate_tree_v2(h,D,d,num_trials):
    ss_time = None
    infection_times = [0]
    last_layer = [0]
    for i in range(h):
        new_last_layer = []
        for t in last_layer:
            for k in range(d):
                new_last_layer += [t + np.random.exponential()]
        infection_times += last_layer
        last_layer = new_last_layer
    infection_times += last_layer
    # choosing different nodes in the last layer to be the super-spreader in each trial
    infection_times_list = [0 for trial in range(num_trials)]
    ss_list = [0 for trial in range(num_trials)]
    num_last_layer = len(last_layer)
    for trial in range(num_trials):
        ss_index = np.random.randint(num_last_layer)
        ss_list[trial] = last_layer[ss_index]
        ss_neighbors = [last_layer[ss_index] + np.random.exponential() for j in range(D)]
        infection_times_list[trial] = sorted(infection_times + ss_neighbors)
    return infection_times_list, ss_list

def infection_curve(T, delta):
    Tmax = max(T)
    num_bins = int(1.0 * Tmax / delta)
    bins = [0 for x in range(num_bins)]
    current_index = 0
    current_num = 0
    for i in range(1, num_bins):
        if current_index >= len(T):
            break
        while T[current_index] < (i + 1) * delta:
            current_num += 1
            current_index += 1
        bins[i] = current_num
    return bins, delta * np.array(range(num_bins))

def derivative(T, delta, k): #a is input array, delta is discretization, k is order of derivative
    delta = delta
    a, time0 = infection_curve(T,delta)
    n = len(a)
    new_array = [0.0 for i in range(n)]
    timestamps = delta * np.array(range(n))
    for t in range(k-2, n - 1):
        derivative_val = 0.0
        for j in range(k+1):
            new_val = comb(k, j)*a[t + (j - k + 1)]
            if (k - j)%2 == 0:
                sign = 1.0
            else:
                sign = -1.0
            derivative_val += sign*new_val
        new_array[t] = derivative_val
    return new_array[k:n-1], timestamps[k:n-1]

# generating data in bulk
def performance_eval(infection_time_list, ss_times_list, delta, k, num_cores=10, parallel=True):
    num_trials = len(infection_time_list)
    est_error_sum = 0.0
    threshold = 1.0 # could also make it scale with delta
    # generating estimation errors in parallel
    if parallel: # if false, then the relevant files are already generated
        Parallel(n_jobs=num_cores)(delayed(runExp)(trial, delta, k, infection_time_list[trial], ss_times_list[trial]) for trial in range(num_trials))
    # processing all the estimation errors
    for trial in range(num_trials):
        filename = 'estimation_error/delta_' + str(delta) + '_k_' + str(k) + '_trial_' + str(trial) + '.npy'
        [est_error, peak_ratio] = np.load(filename)
        if est_error < threshold and peak_ratio > 2.0:
            est_error_sum += 1
    return 1.0*est_error_sum / num_trials

def performance_eval_v2(infection_time_list, ss_times_list, delta, k, num_cores=10, parallel=True):
    num_trials = len(infection_time_list)
    est_error_sum = 0.0
    threshold = 1.0 # could also make it scale with delta
    # generating estimation errors in parallel
    if parallel: # if false, then the relevant files are already generated
        Parallel(n_jobs=num_cores)(delayed(runExp)(trial, delta, k, infection_time_list[trial], ss_times_list[trial]) for trial in range(num_trials))
    # processing all the estimation errors
    for trial in range(num_trials):
        filename = 'estimation_error/delta_' + str(delta) + '_k_' + str(k) + '_trial_' + str(trial) + '.npy'
        [est_error, peak_ratio] = np.load(filename)
        est_error_sum += est_error
    return 1.0*est_error_sum / num_trials

def runExp(trial, delta, k, infection_times, ss_time):
    IC, timestamps = derivative(infection_times, delta, k)
    estimated_ss_time = timestamps[np.argmax((IC))]
    est_error = abs(estimated_ss_time - ss_time)
    peak_ratio = np.max(np.abs(IC)) / np.mean(np.abs(IC))
    # save est_error in a file
    filename = 'estimation_error/delta_' + str(delta) + '_k_' + str(k) + '_trial_' + str(trial) + '.npy'
    np.save(filename, [est_error, peak_ratio])

def generating_data(D, num_trials, num_cores, k_values, delta_values, parallel=True):
    d = 2 # binary tree
    h = 18
    #D = 10000
    #num_trials = 10
    # generating heatmap values in parallel
    infection_time_list, ss_times_list = simulate_tree_v2(h,D,d,num_trials)
    print('simulations complete')

    # generating heatmap
    #k_values = np.arange(2, 31)  # k ranges from 2 to 10 (inclusive)
    #delta_values = np.linspace(0.01, 1.0, 20)  # delta ranges from 0.1 to 0.5
    #heatmap_values = np.array([[performance_eval(infection_time_list, delta, k) for delta in delta_values] for k in k_values])

    heatmap_values = [[0.0 for delta in delta_values] for k in k_values]
    for i in range(len(delta_values)):
        for j in range(len(k_values)):
            delta = delta_values[i]
            k = k_values[j]
            # below, can do performance_eval or performance_eval_v2
            val = performance_eval_v2(infection_time_list, ss_times_list, delta, k, num_cores=num_cores, parallel=parallel)
            heatmap_values[j][i] = val

    heatmap_values = np.array(heatmap_values)
    np.save('heatmaps_si/heatmap_D_' + str(D) + '.npy',heatmap_values)

def generating_data_plot2(D, num_trials, num_cores, k_values, delta_values, parallel=True):
    d = 2 # binary tree
    h = 18
    #D = 10000
    #num_trials = 10
    # generating heatmap values in parallel
    infection_time_list, ss_times_list = simulate_tree_v2(h,D,d,num_trials)
    print('simulations complete')

    # generating heatmap
    #k_values = np.arange(2, 31)  # k ranges from 2 to 10 (inclusive)
    #delta_values = np.linspace(0.01, 1.0, 20)  # delta ranges from 0.1 to 0.5
    #heatmap_values = np.array([[performance_eval(infection_time_list, delta, k) for delta in delta_values] for k in k_values])

    heatmap_values = [[0.0 for delta in delta_values] for k in k_values]
    for i in range(len(delta_values)):
        for j in range(len(k_values)):
            delta = delta_values[i]
            k = k_values[j]
            val = performance_eval(infection_time_list, ss_times_list, delta, k, num_cores=num_cores, parallel=parallel)
            heatmap_values[j][i] = val

    heatmap_values = np.array(heatmap_values)
    np.save('plot2_D_' + str(D) + '.npy',heatmap_values)

def heatmap_plots(D):
    #D = 1000
    k_values = np.arange(1,11) #np.arange(2, 11)  # k ranges from 2 to 20 (inclusive)
    delta_values = np.linspace(0.1,2.0,20) #np.linspace(0.1, 1.0, 20)  # delta ranges from 0.1 to 0.5
    #generating_data(D,200,10,k_values, delta_values,True)
    heatmap_values = np.load('heatmaps_si/heatmap_D_' + str(D) + '.npy')
    plt.figure(figsize=(10, 6))

    # Adjust the extent for k_values to center the ticks
    k_min = k_values.min() - 0.5
    k_max = k_values.max() + 0.5

    plt.imshow(heatmap_values, aspect='auto', cmap='viridis',
               extent=[delta_values.min(), delta_values.max(), k_max, k_min],
               vmin=0, vmax=10)
    cbar = plt.colorbar()
    cbar.set_label(label='Average estimation error', fontsize=18)
    plt.xlabel(r'$\delta$', fontsize=20)
    plt.ylabel(r'$\ell$', fontsize=20)
    plt.title('Heatmap of estimation error, D = ' + str(D), fontsize=20)

    plt.gca().invert_yaxis()  # Optional: invert y-axis to match the typical heatmap style

    # Set the y-ticks to be in the center of the squares
    plt.yticks(k_values)

    # Find the indices of the minimum value in the heatmap
    min_index = np.unravel_index(np.argmin(heatmap_values), heatmap_values.shape)
    min_k_index, min_delta_index = min_index

    # Get the corresponding k and delta values for the minimum value
    min_k = k_values[min_k_index]
    min_delta = delta_values[min_delta_index]
    print('min_k = ' + str(min_k))
    print('min_delta = ' + str(min_delta))
    print('min value of heatmap = ' + str(np.min(heatmap_values)))
    print('corresponding value for first derivative = ' + str(heatmap_values[0][min_delta_index]))
    # let's get the smallest values for the first and second derivatives
    first_smallest = np.min(heatmap_values[0])
    second_smallest = np.min(heatmap_values[1])
    print('smallest value for the first derivative = ' + str(first_smallest))
    print('smallest value for the second derviative = ' + str(second_smallest))
    plt.savefig('tree_sim/heatmap_D_' + str(D) + '.pdf')
    plt.show()


def heatmap_plots_v2(D):
    # 1. Define values
    k_values = np.arange(1, 7)
    delta_values = np.linspace(0.1, 2.0, 20)

    # 2. Load and slice data
    # heatmap_values is (10, 20). subset becomes (6, 20)
    heatmap_values = np.load('heatmaps_si/heatmap_D_' + str(D) + '.npy')
    subset = heatmap_values[0:len(k_values), :]

    # 3. Transpose for flipped axes: subset_t is now (20, 6)
    # This puts 'k' on the X-axis and 'delta' on the Y-axis
    subset_t = subset.T

    # 4. Setup Plot
    plt.figure(figsize=(4,6))

    # Extent: [x_min, x_max, y_min, y_max]
    # X-axis is now k (1 to 6), Y-axis is now delta (0.1 to 2.0)
    k_min, k_max = k_values.min() - 0.5, k_values.max() + 0.5
    d_min, d_max = delta_values.min(), delta_values.max()

    plt.imshow(subset_t, aspect='auto', cmap='viridis',
               extent=[k_min, k_max, d_min, d_max],
               origin='lower',  # Puts delta=0.1 at the bottom
               vmin=0, vmax=10)

    # 5. Labels and Formatting (Fixed LaTeX warnings with raw strings 'r')
    cbar = plt.colorbar()
    cbar.set_label(label='Average estimation error', fontsize=18)

    plt.xlabel(r'Number of derivatives $\ell$', fontsize=18)
    plt.ylabel(r'Discretization $\delta$', fontsize=18)
    plt.title(f'Estimation error, D = {D}', fontsize=18)

    # Set x-ticks to correspond to k_values
    plt.xticks(k_values)

    plt.tight_layout()  # Removes the extra white space
    plt.show()

def plot2():
    D = 10000
    k_values = [2,3,4,5]
    delta_values = np.linspace(0.1, 1.0, 20)
    #generating_data_plot2(D,20,5,k_values, delta_values,False)
    heatmap_values = np.load('heatmap_D_' + str(D) + '.npy')
    for j in range(4):
        plt.plot(delta_values, heatmap_values[j], label=str(k_values[j]))
    plt.legend()
    plt.show()

D = 4000
heatmap_plots_v2(D)
