import numpy as np
import icp
import datatools
import matplotlib.pyplot as plt

if __name__ == "__main__":
   
    # Load pre-processed model point cloud
    print("Extracting MODEL object...")
    model = datatools.load_XYZ_data_to_vec('data/data01_segmented.xyz')[:,:3]
    
    # Load raw data point cloud
    print("Extracting DATA02 object...")
    data02_object = datatools.load_XYZ_data_to_vec('data/data02_object.xyz')
    
    # Load raw data point cloud
    print("Extracting DATA03 object...")
    data03_object = datatools.load_XYZ_data_to_vec('data/data03_object.xyz')

    ref = model
    data = data02_object        # <- Test du modèle correct
    # data = data03_object      # <- Test du modèle déformé

    print('Reference size : '+str(ref.shape))
    print('Raw data  size : '+str(data.shape))
    
    ##########################################################################
    # Call ICP:
    #   Here you have to call the icp function in icp library, get its return
    #   variables and apply the transformation to the model in order to overlay
    #   it onto the reference model.

    print("\nRunning ICP alignment...")
    matrix, errors, iterations, total_time = icp.icp(data, ref, max_iterations=50, tolerance=1e-5)
    print("ICP finished!")
    print(f"Converged in {iterations+1} iterations.")
    print(f"Total time: {total_time:.3f} s")
    print(f"Final mean error: {errors[-1]:.6f}")

    ##########################################################################
    # Apply transformation to align data onto the reference

    homogeneous_data = np.ones((data.shape[0], 4))
    homogeneous_data[:, :3] = np.copy(data)

    transformed_data = np.dot(matrix, homogeneous_data.T).T
    transformed_data = np.delete(transformed_data, 3, axis=1)

    ##########################################################################
    # Draw results
    fig = plt.figure(1, figsize=(20, 5))
    ax = fig.add_subplot(131, projection='3d')
    datatools.draw_data(ref, title='Reference', ax=ax)

    ax = fig.add_subplot(132, projection='3d')
    datatools.draw_data_and_ref(data, ref=ref, title='Raw data', ax=ax)

    ax = fig.add_subplot(133, projection='3d')
    datatools.draw_data_and_ref(transformed_data, ref=ref, title='Registered data', ax=ax)

    ##########################################################################
    # Display error progress over iterations
    fig1 = plt.figure(2, figsize=(20,3))
    it = np.arange(0, len(errors), 1)
    plt.plot(it, errors, 'b-', linewidth=2)
    plt.ylabel('Residual distance')
    plt.xlabel('Iterations')
    plt.title(f'Total elapsed time: {total_time:.3f} s')
    plt.grid(True)
    plt.show(block=True)

    np.savetxt("my_model.xyz", transformed_data)
