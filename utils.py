import numpy as np
import xarray as xr


def float2inttime(float_time):
    year = int(float_time)
    month = int((float_time - year) * 12) + 1
    return year, month

def save_da_result(save_pool,save_time,main_path,logger=None):
    if len(save_pool) == 0:
        logger.info("No data to save")
        return [],[]
    else:
        save_pool = np.array(save_pool)
        save_time = np.array(save_time)
        time_s = save_time[0]
        time_e = save_time[-1]
        year_s, month_s = float2inttime(time_s)
        year_e, month_e = float2inttime(time_e)
        save_path = main_path + "./data/{}-{}_{}-{}.nc".format(year_s,month_s,year_e,month_e)
        coords = {'time': save_time,'ens_num': np.arange(save_pool.shape[1]),'pc_num': np.arange(save_pool.shape[2])}
        dataarray = xr.DataArray(save_pool,coords=coords)
        dataset = xr.Dataset({'pcs': dataarray})
        dataset.to_netcdf(save_path)
        logger.info("Data saved at: {}, time: from {}-{} to {}-{}, data_length: {}".format(save_path,year_s,month_s,year_e,month_e,save_pool.shape[0]))
        save_number = save_pool.shape[0]
        return [],[],save_number
    
    
def plot_loss_history(cost_history, cost_b_history=None, cost_o_history=None, main_path=None, logger=None):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    plt.plot(cost_history, label='Total Cost', color='blue')
    if cost_b_history is not None:
        plt.plot(cost_b_history, label='Background Cost', color='orange')
    if cost_o_history is not None:
        plt.plot(cost_o_history, label='Observation Cost', color='green')
    plt.yscale('log')
    plt.xlabel('Iteration')
    plt.ylabel('Cost')
    plt.title('Cost Function History')
    plt.legend()
    plt.grid(True)
    if main_path is not None:
        plot_path = main_path + "./cost_history.png"
        plt.savefig(plot_path)
        if logger:
            logger.info(f"Cost history plot saved at: {plot_path}")
        plt.close()
    else:
        plt.show()