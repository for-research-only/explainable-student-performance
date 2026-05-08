import os
import unittest
import dill

from config import GLOBAL_RANDOM_SEED
from preprocessing import (
    expand_2nd_dim_of_input_datasets,
    prepare_2021_spring_fall,
    prepare_train_test_data_by_semester_indexs,
    pad_data)


class Datasets(unittest.TestCase):
    dataset_path = None  # The path to the saved datasets

    def __init__(self, random_seed=GLOBAL_RANDOM_SEED):
        super().__init__()
        self._random_seed = random_seed
        # self._prep_data_2021_spring_fall = None
        # self._prep_data_2021_spring_fall_expand_2nd_dim = None

    @property
    def random_seed(self):
        return self._random_seed

    @random_seed.setter
    def random_seed(self, new_random_seed):
        if new_random_seed != self._random_seed:
            self._random_seed = new_random_seed
            # Reset the datasets
            self._prep_data_2021_spring_fall = None
            self._prep_data_2021_spring_fall_expand_2nd_dim = None

    # @property
    # def prep_data_2021_spring_fall(self):
    #     if self._prep_data_2021_spring_fall is None:
    #         dataset, header = prepare_2021_spring_fall(
    #             random_seed=self._random_seed)
    #         self._prep_data_2021_spring_fall = dataset

    #     # Copy the dictionary to prevent changes to the original data
    #     ret = dict()
    #     for key in self._prep_data_2021_spring_fall:
    #         ret[key] = self._prep_data_2021_spring_fall[key].copy()

    #     return ret

    # @property
    # def prep_data_2021_spring_fall_expand_2nd_dim(self):
    #     if self._prep_data_2021_spring_fall_expand_2nd_dim is None:
    #         self._prep_data_2021_spring_fall_expand_2nd_dim = \
    #             expand_2nd_dim_of_input_datasets(
    #                 original_datasets=self.prep_data_2021_spring_fall)

    #     # Copy the dictionary to prevent changes to the original data
    #     ret = dict()
    #     for key in self._prep_data_2021_spring_fall_expand_2nd_dim:
    #         ret[key] = self._prep_data_2021_spring_fall_expand_2nd_dim[key].copy()
    #     return ret

    @staticmethod
    def _get_datasets_by_years(
            years, random_seed=GLOBAL_RANDOM_SEED, use_skfold=False,
            num_folds=10, feature_group='all', **kwargs
    ):
        """
        Get datasets by years.

        :param years: The years to get datasets for. Can be '2021', '2021-2022', or '2021-2022s'.
        :param random_seed: The random seed to use for splitting the data.
        :param use_skfold: Whether to use Stratified K-Folds for cross-validation.
        :param num_folds: The number of folds to use for cross-validation.
        :param feature_group: The feature group to use. Can be 'homework_exam_fin_grade', 'lab_exercise_exam_fin_grade',
                             'activity_exam_fin_grade', or 'all'.
        :param kwargs: Additional keyword arguments for noise parameters.
        :return ret: a dictionary containing everything
        :return header: the header of the datasets
        :return original_dataset: the original dataset before splitting
        """
        ret, original_dataset = None, None
        if years == '2021':
            if feature_group is not None:
                raise DeprecationWarning(
                    "Feature group is not used in this case")

            # Get the original datasets
            lr_datasets, header, original_dataset = prepare_2021_spring_fall(
                random_seed=random_seed, use_skfold=use_skfold, num_folds=num_folds)
            rnn_datasets = pad_data(original_datasets=lr_datasets)
            nn_datasets = lr_datasets
            knn_datasets = lr_datasets

            # # Get the noise parameters
            # simple_noise_params = kwargs.get('simple_noise_params', {})
            # # Get the simple noisy datasets
            # lr_datasets_simple_noisy = add_simple_noise(
            #     original_datasets=lr_datasets, **simple_noise_params)
            # rnn_datasets_simple_noisy = expand_2nd_dim_of_input_datasets(
            #     original_datasets=lr_datasets_simple_noisy)
            # nn_datasets_simple_noisy = lr_datasets_simple_noisy

            # # Get the featurewise noise parameters
            # featurewise_noise_params = kwargs.get(
            #     'featurewise_noise_params', {})
            # # Get the featurewise noisy datasets
            # lr_datasets_featurewise_noisy = add_featurewise_noise(
            #     original_datasets=lr_datasets, **featurewise_noise_params)
            # rnn_datasets_featurewise_noisy = expand_2nd_dim_of_input_datasets(
            #     original_datasets=lr_datasets_featurewise_noisy)
            # nn_datasets_featurewise_noisy = lr_datasets_featurewise_noisy

            ret = {
                '2021': {
                    'original': {
                        'lr': lr_datasets,
                        'rnn': rnn_datasets,
                        'nn': nn_datasets,
                        'knn': knn_datasets,
                        'params': {}
                    }
                    #     'simple_noisy': {
                    #         'lr': lr_datasets_simple_noisy,
                    #         'rnn': rnn_datasets_simple_noisy,
                    #         'nn': nn_datasets_simple_noisy,
                    #         'params': simple_noise_params
                    #     },
                    #     'featurewise_noisy': {
                    #         'lr': lr_datasets_featurewise_noisy,
                    #         'rnn': rnn_datasets_featurewise_noisy,
                    #         'nn': nn_datasets_featurewise_noisy,
                    #         'params': featurewise_noise_params
                    #     }
                }
            }
        elif years == '2021-2022':
            lr_datasets, header, original_dataset = prepare_train_test_data_by_semester_indexs(
                indexes_of_semesters_for_training=[0, 1, 2],
                indexes_of_semesters_for_testing=[3],
                random_seed=random_seed,
                use_skfold=use_skfold, num_folds=num_folds,
                feature_group=feature_group
            )

            # For RNN implemented with Tensorflow
            # rnn_datasets = pad_data(original_datasets=lr_datasets)
            # For RNN implemented with PyTorch
            rnn_datasets = expand_2nd_dim_of_input_datasets(
                original_datasets=lr_datasets)
            nn_datasets = lr_datasets
            knn_datasets = lr_datasets

            ret = {
                '2021-2022': {
                    'original': {
                        'lr': lr_datasets,
                        'rnn': rnn_datasets,
                        'nn': nn_datasets,
                        'knn': knn_datasets,
                        'params': {}
                    }
                }
            }
        elif years == '2021-2022s' or years == '2021-2022S':
            lr_datasets, header, original_dataset = prepare_train_test_data_by_semester_indexs(
                indexes_of_semesters_for_training=[0, 1],
                indexes_of_semesters_for_testing=[2],
                random_seed=random_seed,
                use_skfold=use_skfold, num_folds=num_folds,
                feature_group=feature_group
            )
            rnn_datasets = pad_data(original_datasets=lr_datasets)
            nn_datasets = lr_datasets

            ret = {
                '2021-2022s': {
                    'original': {
                        'lr': lr_datasets,
                        'rnn': rnn_datasets,
                        'nn': nn_datasets,
                        'knn': knn_datasets,
                        'params': {}
                    }
                }
            }
        else:
            raise RuntimeError('Unexpected Year(s)')

        return ret, header, original_dataset

    @classmethod
    def _get_and_save_datasets_by_years(
            cls,
            years, random_seed=GLOBAL_RANDOM_SEED, use_skfold=False,
            num_folds=10, folder_path='data', feature_group='all',
            # "homework_exam_fin_grade", "lab_exercise_exam_fin_grade", "activity_exam_fin_grade", "all"
            hostname_in_extension=None,
            **kwargs
    ):
        """
        Get datasets by years and save them to a file.

        :param years: The years to get datasets for. Can be '2021', '2021-2022', or '2021-2022s'.
        :param random_seed: The random seed to use for splitting the data.
        :param use_skfold: Whether to use Stratified K-Folds for cross-validation.
        :param num_folds: The number of folds to use for cross-validation.
        :param folder_path: The folder path to save the datasets.
        :param feature_group: The feature group to use. Can be 'homework_exam_fin_grade', 'lab_exercise_exam_fin_grade',
                             'activity_exam_fin_grade', or 'all'.
        :param hostname_in_extension: Optional hostname to append to the file name.
        :param kwargs: Additional keyword arguments for noise parameters.
        :return datasets: a dictionary containing everything
        :return header: the header of the datasets
        :return original_dataset: the original dataset before splitting
        """
        datasets, header, original_dataset = cls._get_datasets_by_years(
            years=years, random_seed=random_seed, use_skfold=use_skfold,
            num_folds=num_folds, feature_group=feature_group, **kwargs
        )

        datasets['header'] = header
        datasets['before_split'] = original_dataset

        if hostname_in_extension is None:
            hostname_in_extension = ''
        else:
            hostname_in_extension = hostname_in_extension + '.'

        if use_skfold:
            path = f'{folder_path}/{years}_random_seed_{random_seed}_{feature_group}_skfold.{hostname_in_extension}pkl'
        else:
            path = f'{folder_path}/{years}_random_seed_{random_seed}_{feature_group}.{hostname_in_extension}pkl'

        # Save the datasets
        with open(path, 'wb') as f:
            dill.dump(datasets, f)

        print(f'Saved datasets to {path}')
        cls.dataset_path = path
        return datasets, header, original_dataset

    @classmethod
    def _load_saved_datasets_by_years(
            cls, years, random_seed=GLOBAL_RANDOM_SEED, folder_path='data',
            use_skfold=False, num_folds=10, feature_group='all', hostname_in_extension=None, **kwargs
    ):
        """
        Load saved datasets by years.

        :param years: The years to load datasets for. Can be '2021', '2021-2022', or '2021-2022s'.
        :param random_seed: The random seed to use for splitting the data.
        :param folder_path: The folder path to load the datasets from.
        :param use_skfold: Whether to use Stratified K-Folds for cross-validation.
        :param num_folds: The number of folds to use for cross-validation.
        :param feature_group: The feature group to use. Can be 'homework_exam_fin_grade', 'lab_exercise_exam_fin_grade',
                             'activity_exam_fin_grade', or 'all'.
        :param hostname_in_extension: Optional hostname to append to the file name.
        :param kwargs: Additional keyword arguments for noise parameters.
        :return datasets: a dictionary containing everything
        :return header: the header of the datasets
        :return original_dataset: the original dataset before splitting
        """
        if hostname_in_extension is None:
            hostname_in_extension = ''
        else:
            hostname_in_extension = hostname_in_extension + '.'

        if use_skfold:
            path = f'{folder_path}/{years}_random_seed_{random_seed}_{feature_group}_skfold.{hostname_in_extension}pkl'
        else:
            path = f'{folder_path}/{years}_random_seed_{random_seed}_{feature_group}.{hostname_in_extension}pkl'

        # Check if the file exists
        if not os.path.exists(path):
            # Search in the parent directory
            path = os.path.join('..', path)

        # Load the datasets
        with open(path, 'rb') as f:
            datasets = dill.load(f)

        cv = datasets.get('cv', None)
        if cv is not None:
            assert cv.get_n_splits() == num_folds

        cls.dataset_path = path
        return datasets, datasets['header'], datasets.get('before_split', None)


def main():
    print("Generate datasets for 2021-2022")
    # To use sythetic data, append "synthetic" to parameter feature_group.
    # For example, feature_group='homework_synthetic'
    Datasets._get_and_save_datasets_by_years(
        years='2021-2022',
        use_skfold=False,
        # feature_group='homework_exam_fin_grade_synthetic'
        # feature_group='homework_synthetic'
        # feature_group='homework_exam_fin_grade'
        feature_group='all'
    )


if __name__ == "__main__":
    main()
    print('Finish')
